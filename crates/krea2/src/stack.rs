//! Blocks of a model that is larger than the graphics card: all of them wait in main
//! memory, as many as fit have a copy on the card, and the others are copied for their
//! turn.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

use candle_core::{Device, Result, Tensor};

use crate::gpu;
use crate::laps::{lap, note};

/// Graphics memory that stays free at the fullest moment of a step.
pub const SPARE: usize = 1_000_000_000;
/// Graphics memory that stays free when the app is making room for another app, such as a game.
pub const RESPECT_SPARE: usize = 4_000_000_000;

static RESPECT: AtomicBool = AtomicBool::new(false);

/// Whether the app is making room for another app right now.
pub fn respecting() -> bool {
    RESPECT.load(Ordering::Relaxed)
}

/// Says whether another app is to be respected: from now on more memory stays free on the card.
pub fn set_respect(on: bool) {
    RESPECT.store(on, Ordering::Relaxed);
}

/// How much graphics memory the app leaves free.
pub fn spare() -> usize {
    if respecting() { RESPECT_SPARE } else { SPARE }
}

/// While another app is respected, how many blocks of `block` bytes may stay on the card for a
/// picture: at most half of what fits beside `RESPECT_SPARE`, because every step needs memory
/// of its own for the work between the blocks. `free` is the graphics memory free before the
/// blocks are put on the card.
pub fn respect_blocks(free: usize, block: usize) -> usize {
    free.saturating_sub(RESPECT_SPARE) / 2 / block.max(1)
}

pub trait Block: Sized {
    fn to_device(&self, device: &Device) -> Result<Self>;
    /// Bytes.
    fn size(&self) -> usize;
}

pub struct Stack<B> {
    /// In main memory.
    all: Vec<B>,
    /// Copies of the first ones on the card.
    awake: Vec<B>,
    resident: usize,
    /// Most blocks that may stay on the card at once, whatever `adapt` finds room for.
    limit: usize,
    device: Device,
    /// The least free memory seen on the card during the last step.
    lowest: Cell<Option<usize>>,
}

impl<B: Block> Stack<B> {
    pub fn new(all: Vec<B>, resident: usize, device: &Device) -> Self {
        let resident = resident.min(all.len());
        Self { resident, all, awake: Vec::new(), limit: usize::MAX, device: device.clone(), lowest: Cell::new(None) }
    }

    /// How many blocks `wake` puts on the card.
    pub fn set_resident(&mut self, blocks: usize) {
        self.resident = blocks.min(self.all.len()).min(self.limit);
        self.awake.truncate(self.resident);
    }

    /// Sets the blocks kept on the card for a picture. While another app is respected they are
    /// also capped to `respect_blocks`, so the steps keep `RESPECT_SPARE` free.
    pub fn fit_picture(&mut self, blocks: usize) {
        self.limit = if respecting() {
            gpu::memory(&self.device).map_or(0, |(free, _)| respect_blocks(free, self.block_size()))
        } else {
            usize::MAX
        };
        self.set_resident(blocks);
    }

    /// Caps how many blocks stay on the card at once, also for a later `adapt`.
    pub fn set_limit(&mut self, blocks: usize) {
        self.limit = blocks;
        if self.resident > blocks {
            self.set_resident(blocks);
        }
    }

    pub fn resident(&self) -> usize {
        self.resident
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.all.len()
    }

    /// The first one, in main memory.
    pub fn first(&self) -> Option<&B> {
        self.all.first()
    }

    /// Bytes in one block.
    pub fn block_size(&self) -> usize {
        self.all.first().map_or(0, B::size)
    }

    /// Keeps more or fewer blocks on the card, after what the last step needed.
    /// Windows does not refuse memory when the card is full. It uses main memory
    /// in its place, which is many times slower.
    /// `ignore` leaves all as it is, after a step that was not like the others.
    pub fn adapt(&mut self, ignore: bool) -> Result<()> {
        let spare = spare();
        let (Some(free), size) = (self.lowest.take(), self.block_size().max(1)) else { return Ok(()) };
        if ignore {
            return Ok(());
        }
        let before = self.resident;
        if free < spare {
            self.set_resident(before.saturating_sub((spare - free).div_ceil(size)));
        } else {
            self.set_resident((before + (free - spare) / size).min(self.limit));
        }
        if self.resident != before {
            note(format!("{:.1} GB was free at the fullest moment: {before} blocks on the GPU, now {}", free as f64 / 1e9, self.resident));
        }
        // `wake` before the next step brings the new ones: there, a full card is no
        // reason to give up.
        self.device.synchronize()
    }

    /// Fills the card.
    pub fn wake(&mut self) -> Result<()> {
        while self.awake.len() < self.resident {
            self.awake.push(self.all[self.awake.len()].to_device(&self.device)?);
        }
        Ok(())
    }

    pub fn sleep(&mut self) {
        self.awake.clear();
    }

    /// Those in main memory, to change them. The copies would miss it, so they go.
    pub fn all_mut(&mut self) -> &mut [B] {
        self.sleep();
        &mut self.all
    }

    /// Sends `x` through all blocks, or all but one.
    pub fn run(&self, x: Tensor, skip: Option<usize>, forward: impl Fn(&B, &Tensor) -> Result<Tensor>) -> Result<Tensor> {
        self.run_until(x, skip, forward, || false)?.ok_or_else(|| candle_core::Error::msg("stopped"))
    }

    /// `run`, asking `stopped` before each block; `None` when it says yes, so that a long step
    /// can be given up part way through.
    pub fn run_until(&self, mut x: Tensor, skip: Option<usize>, forward: impl Fn(&B, &Tensor) -> Result<Tensor>, mut stopped: impl FnMut() -> bool) -> Result<Option<Tensor>> {
        for (i, block) in self.all.iter().enumerate().filter(|(i, _)| Some(*i) != skip) {
            if stopped() {
                return Ok(None);
            }
            x = match self.awake.get(i) {
                Some(copy) => forward(copy, &x)?,
                None => {
                    lap("the rest")?;
                    let copy = block.to_device(&self.device)?;
                    lap("copying from main memory")?;
                    forward(&copy, &x)?
                }
            };
            // Memory that was used and is free again counts as used until the
            // step ends, so this also sees the peaks inside the block.
            if let Some((free, _)) = gpu::memory(&self.device) {
                self.lowest.set(Some(self.lowest.get().map_or(free, |l| l.min(free))));
            }
        }
        Ok(Some(x))
    }

    /// `run_until`, but before each block it drops the blocks kept on the card while another
    /// app is respected, so room is made for an app opened in the middle of a step too and
    /// not only between steps.
    pub fn run_until_respecting(&mut self, mut x: Tensor, skip: Option<usize>, forward: impl Fn(&B, &Tensor) -> Result<Tensor>, mut stopped: impl FnMut() -> bool) -> Result<Option<Tensor>> {
        for (i, block) in self.all.iter().enumerate().filter(|(i, _)| Some(*i) != skip) {
            if stopped() {
                return Ok(None);
            }
            if respecting() {
                let keep = if self.limit == usize::MAX {
                    // Respect just started during this step: keep only blocks that leave the
                    // reserve free right now.
                    let size = self.block_size().max(1);
                    gpu::memory(&self.device).map_or(0, |(free, _)| free.saturating_sub(spare()) / 2 / size)
                } else {
                    self.limit
                };
                if self.awake.len() > keep {
                    self.awake.truncate(keep);
                    self.device.synchronize()?;
                }
            }
            x = match self.awake.get(i) {
                Some(copy) => forward(copy, &x)?,
                None => {
                    lap("the rest")?;
                    let copy = block.to_device(&self.device)?;
                    lap("copying from main memory")?;
                    forward(&copy, &x)?
                }
            };
            // Memory that was used and is free again counts as used until the
            // step ends, so this also sees the peaks inside the block.
            if let Some((free, _)) = gpu::memory(&self.device) {
                self.lowest.set(Some(self.lowest.get().map_or(free, |l| l.min(free))));
            }
        }
        Ok(Some(x))
    }
}
