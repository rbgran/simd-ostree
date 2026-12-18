use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(2685821657736338717u64)) >> 32) as u32
    }
}

fn median5(mut v: [f64; 5]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[2]
}

fn run_size(n: usize, q: usize) {
    let mut rng = Rng(0x123456789abcdef0u64 ^ (n as u64));
    let stride: u32 = 2654435761u32 | 1u32;
    let mut init_keys = Vec::with_capacity(n);
    for i in 0..n {
        init_keys.push((((i as u32).wrapping_mul(stride)) & 0x7FFFFFFFu32) << 1);
    }
    let mut q_contains = Vec::with_capacity(q);
    for i in 0..q {
        let base = init_keys[(rng.next() as usize) % n];
        q_contains.push(if (i & 1) == 1 { base } else { base | 1u32 });
    }
    // Consume same RNG steps as bench.c for rank/select/zipf
    for _ in 0..q { let _ = rng.next(); let _ = rng.next(); let _ = rng.next(); }

    let mut live = init_keys.clone();
    let mut q_del = Vec::with_capacity(q);
    let mut q_ins = Vec::with_capacity(q);
    let mut next_seq = n as u32;
    for _ in 0..q {
        let slot = (rng.next() as usize) % n;
        q_del.push(live[slot]);
        let nk = ((next_seq.wrapping_mul(stride)) & 0x7FFFFFFFu32) << 1;
        next_seq = next_seq.wrapping_add(1);
        q_ins.push(nk);
        live[slot] = nk;
    }

    let mut set: BTreeSet<u32> = BTreeSet::new();
    for &k in &init_keys { set.insert(k); }

    let mut t_cont = [0.0; 5];
    let mut t_lb = [0.0; 5];
    let mut t_churn = [0.0; 5];
    let mut sink: u64 = 0;

    for tr in 0..5 {
        let t0 = Instant::now();
        let mut acc: u64 = 0;
        for &k in &q_contains { acc += set.contains(&k) as u64; }
        t_cont[tr] = t0.elapsed().as_nanos() as f64 / (q as f64);
        sink ^= acc;

        let t0 = Instant::now();
        let mut acc: u64 = 0;
        for &k in &q_contains {
            if let Some(&v) = set.range(k..).next() { acc += v as u64; }
        }
        t_lb[tr] = t0.elapsed().as_nanos() as f64 / (q as f64);
        sink ^= acc;
    }
    let chunk = q / 5;
    for tr in 0..5 {
        let base = tr * chunk;
        let t0 = Instant::now();
        let mut acc: u64 = 0;
        for i in 0..chunk {
            acc += set.remove(&q_del[base + i]) as u64;
            acc += set.insert(q_ins[base + i]) as u64;
        }
        t_churn[tr] = t0.elapsed().as_nanos() as f64 / (2.0 * chunk as f64);
        sink ^= acc;
    }
    black_box(sink);
    println!(
        "Rust BTreeSet N={:<7} | contains={:6.1} ns | lower_bound={:6.1} ns | churn_ins_del={:6.1} ns",
        n, median5(t_cont), median5(t_lb), median5(t_churn)
    );
}

fn main() {
    run_size(1_000, 500_000);
    run_size(16_000, 500_000);
    run_size(256_000, 500_000);
    run_size(4_000_000, 300_000);
}
