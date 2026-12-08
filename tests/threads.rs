//! Resamplers are owned per stream and may move between threads (a worker
//! pool hands streams around), or be shared read-only.

use fast_audio_resampler::{Resampler, ResamplerConfig};

fn send_and_sync<T: Send + Sync>() {}

#[test]
fn resamplers_are_send_and_sync() {
    send_and_sync::<Resampler<f32>>();
    send_and_sync::<Resampler<i16>>();
}

#[test]
fn a_resampler_moved_to_another_thread_keeps_its_stream() {
    let mut r = Resampler::<i16>::new(ResamplerConfig::new(8000, 16_000, 1)).unwrap();
    let mut here = Vec::new();
    r.process(&[1000; 160], &mut here).unwrap();
    let there = std::thread::spawn(move || {
        let mut out = Vec::new();
        r.process(&[1000; 160], &mut out).unwrap();
        out
    })
    .join()
    .unwrap();
    assert_eq!(there.len(), 320);
}
