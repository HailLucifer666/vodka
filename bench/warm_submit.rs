//! Standalone CPU benchmark: `rustc --edition=2024 -O bench/warm_submit.rs -o bench/warm_submit.exe`.
//! No game binary, GPU, D3D12 call, shader compile, pipeline lookup, or real fence wait runs here.

#[path = "../crates/larp-gpu/src/host/group_actions.rs"]
mod group_actions;

use group_actions::{plan_group_actions, GroupAction};
use std::hint::black_box;
use std::time::{Duration, Instant};

const RUNS: usize = 100;
const RESOURCES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Draw {
    order: u32,
    pipeline: u16,
    reads: [u16; 2],
    writes: u16,
}

fn warm_input(count: usize) -> Vec<Draw> {
    // These are already-resolved pipeline and resource IDs. The fixed dependency
    // pattern makes draw i read a resource written by draw i-1.
    (0..count).map(|i| Draw {
        order: i as u32,
        pipeline: (i % 32) as u16,
        reads: [((i + RESOURCES - 1) % RESOURCES) as u16, ((i + 17) % RESOURCES) as u16],
        writes: (i % RESOURCES) as u16,
    }).collect()
}

fn prepare(draws: &[Draw]) -> Vec<Draw> {
    // CPU mock for a warm list: copy resolved commands into submit-ready storage.
    // It does not model State::bind, descriptor heaps, or actual command recording.
    let mut commands = Vec::with_capacity(draws.len());
    commands.extend_from_slice(draws);
    black_box(&commands);
    commands
}

fn submit(commands: &[Draw], ends: &[usize]) -> Vec<Draw> {
    let mut sent = Vec::with_capacity(commands.len());
    for action in plan_group_actions(ends) {
        if let GroupAction::ExecuteAndSignal(start, end) = action {
            sent.extend_from_slice(&commands[start..end]);
        }
    }
    sent.extend_from_slice(&commands[ends.last().copied().unwrap_or(0)..]);
    black_box(&sent);
    sent
}

fn verify(reference: &[Draw], submitted: &[Draw]) -> Result<(), String> {
    if reference.len() != submitted.len() {
        return Err(format!("draw count {} != {}", submitted.len(), reference.len()));
    }
    for (i, (expected, actual)) in reference.iter().zip(submitted).enumerate() {
        if expected != actual {
            return Err(format!("draw {i}: expected {expected:?}, got {actual:?}"));
        }
    }
    Ok(())
}

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn run(count: usize) {
    let reference = warm_input(count);
    let ends = [count / 4, count / 2];
    for _ in 0..20 {
        let commands = prepare(black_box(&reference));
        let submitted = submit(black_box(&commands), &ends);
        verify(&reference, &submitted).expect("warmup order and resource uses");
    }
    let mut prep = Vec::with_capacity(RUNS);
    let mut send = Vec::with_capacity(RUNS);
    let mut waits = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let start = Instant::now();
        let commands = prepare(black_box(&reference));
        prep.push(start.elapsed());
        let start = Instant::now();
        let submitted = submit(black_box(&commands), &ends);
        send.push(start.elapsed());
        let start = Instant::now();
        // Mock fence: no GPU exists, so a real wait cannot be measured.
        black_box(&submitted);
        waits.push(start.elapsed());
        verify(&reference, &submitted).expect("exact order and resource uses");
    }
    println!("{count} draws, {RUNS} runs: median CPU prepare {:?}, mock submission {:?}, mock wait {:?} (no GPU)",
        median(prep), median(send), median(waits));
}

fn main() {
    for count in [5_000, 10_000] { run(count); }
    let reference = warm_input(5_000);
    let mut corrupt = submit(&reference, &[1_250, 2_500]);
    corrupt.swap(12, 13);
    assert!(verify(&reference, &corrupt).is_err(), "negative control must catch reordering");
    println!("negative control: swapped draws 12 and 13 detected");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_action_plan_preserves_draw_order_and_resources() {
        for count in [5_000, 10_000] {
            let reference = warm_input(count);
            let sent = submit(&prepare(&reference), &[count / 4, count / 2]);
            verify(&reference, &sent).unwrap();
        }
    }

    #[test]
    fn negative_control_catches_reordered_draws() {
        let reference = warm_input(5_000);
        let mut sent = submit(&reference, &[1_250, 2_500]);
        sent.swap(12, 13);
        assert!(verify(&reference, &sent).unwrap_err().contains("draw 12"));
    }

    #[test]
    fn collapsed_group_mark_reuses_previous_signal() {
        let actions: Vec<_> = plan_group_actions(&[0, 0, 2, 2]).collect();
        assert_eq!(actions, [GroupAction::SignalEmpty, GroupAction::ReusePreviousMark,
            GroupAction::ExecuteAndSignal(0, 2), GroupAction::ReusePreviousMark]);
    }
}
