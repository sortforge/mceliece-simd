module

@[expose] public section

namespace McElieceAvx512

/-!
# Formal Verification of AVX-512 Classic McEliece Algebraic Identities

Certifies:
1. **Nassimi-Sahni Conjugate-Inverse Identity** (`pbar_pow_inv_eq_conj`):
   For any bijection `π` and pair-flip involution `τ` (`τ (τ x) = x`),
   `pbar = π ∘ τ ∘ π⁻¹ ∘ τ` satisfies `(pbar^[k])⁻¹ = τ ∘ pbar^[k] ∘ τ` for all `k`.
   This certifies eliminating every `p⁻¹` sort in `controlbits` (`w ≥ 7`).
2. **Sort-Free `vpermi2w` (`w ≤ 6`) Cycle-Min Doubling & Pairwise-CSWAP Equivalence**:
   Proves in-register permutation composition `c'(y) = min(c y, c (p y))` and
   branchless pairwise cswap for `L` are pointwise identical to SUPERCOP's sort-based steps.
3. **CT-M4RI (`k = 5`, `vpermi2d`) 32-Entry Table Construction & Zero-Index Pivot Masking**:
   Proves the 7-instruction `vpternlog` + `vpxor` table `(T_lo, T_hi)` computes the exact
   GF(2) linear combination `⊕_{j < 5} bit_j(idx) · p_j`, satisfies `T[0] = 0`, and
   simultaneously zeroes all 5 pivot columns on non-pivot rows while leaving pivot rows
   untouched under branchless zero-index masking.
-/

/-! ## Part 1: Nassimi-Sahni Conjugate-Inverse & Sort-Free `vpermi2w` Controlbits -/

def iterFn {α : Type} (f : α → α) : Nat → α → α
  | 0,     x => x
  | k + 1, x => f (iterFn f k x)

theorem iterFn_succ_right {α : Type} (f : α → α) (k : Nat) (x : α) :
    iterFn f (k + 1) x = iterFn f k (f x) := by
  induction k with
  | zero => rfl
  | succ n ih => exact congrArg f ih

theorem iterFn_add {α : Type} (f : α → α) (a b : Nat) (x : α) :
    iterFn f (a + b) x = iterFn f a (iterFn f b x) := by
  induction a with
  | zero => simp [iterFn]
  | succ n ih => rw [Nat.succ_add]; simp only [iterFn, ih]

/-- Pair-flip involution `τ x = x ^^^ 1` on `Nat`. -/
def tau (x : Nat) : Nat := x ^^^ 1

theorem tau_invol (x : Nat) : tau (tau x) = x := by
  simp only [tau]
  apply Nat.eq_of_testBit_eq
  intro i
  simp [Nat.testBit_xor]

/-- Given bijection `(π, πinv)` and involution `τ`, define `pbar y = π (τ (πinv (τ y)))`. -/
def pbar {α : Type} (π πinv τ : α → α) (y : α) : α :=
  π (τ (πinv (τ y)))

/-- Base conjugate-inverse identity: `pbar (τ (pbar (τ y))) = y`. -/
theorem pbar_inv_right {α : Type} (π πinv τ : α → α)
    (hπl : ∀ x, πinv (π x) = x) (hπr : ∀ y, π (πinv y) = y)
    (hτ : ∀ x, τ (τ x) = x) (y : α) :
    pbar π πinv τ (τ (pbar π πinv τ (τ y))) = y := by
  simp only [pbar, hτ, hπl, hπr]

/-- Left conjugate-inverse identity: `τ (pbar (τ (pbar y))) = y`. -/
theorem pbar_inv_left {α : Type} (π πinv τ : α → α)
    (hπl : ∀ x, πinv (π x) = x) (hπr : ∀ y, π (πinv y) = y)
    (hτ : ∀ x, τ (τ x) = x) (y : α) :
    τ (pbar π πinv τ (τ (pbar π πinv τ y))) = y := by
  simp only [pbar, hτ, hπl, hπr]

/-- Iterated conjugate-inverse identity: `(pbar^[k])⁻¹ = τ ∘ pbar^[k] ∘ τ` for all `k`. -/
theorem pbar_pow_inv_right {α : Type} (π πinv τ : α → α)
    (hπl : ∀ x, πinv (π x) = x) (hπr : ∀ y, π (πinv y) = y)
    (hτ : ∀ x, τ (τ x) = x) (k : Nat) (y : α) :
    iterFn (pbar π πinv τ) k (τ (iterFn (pbar π πinv τ) k (τ y))) = y := by
  induction k generalizing y with
  | zero => simp [iterFn, hτ]
  | succ n ih =>
    rw [iterFn_succ_right (pbar π πinv τ) n]
    simp only [iterFn]
    have h1 := pbar_inv_right π πinv τ hπl hπr hτ (iterFn (pbar π πinv τ) n (τ y))
    have h2 : pbar π πinv τ (τ (pbar π πinv τ (iterFn (pbar π πinv τ) n (τ y)))) =
              τ (iterFn (pbar π πinv τ) n (τ y)) := by
      have := pbar_inv_right π πinv τ hπl hπr hτ (τ (iterFn (pbar π πinv τ) n (τ y)))
      simpa [hτ] using this
    rw [h2]
    exact ih y

/-- Left iterated conjugate-inverse identity: `τ (pbar^[k] (τ (pbar^[k] y))) = y`. -/
theorem pbar_pow_inv_left {α : Type} (π πinv τ : α → α)
    (hπl : ∀ x, πinv (π x) = x) (hπr : ∀ y, π (πinv y) = y)
    (hτ : ∀ x, τ (τ x) = x) (k : Nat) (y : α) :
    τ (iterFn (pbar π πinv τ) k (τ (iterFn (pbar π πinv τ) k y))) = y := by
  have h := pbar_pow_inv_right π πinv τ hπl hπr hτ k (τ y)
  have := congrArg τ h
  simpa [hτ] using this

/-- Equivalence between sort-by-`p⁻¹` lookup and direct `vpermi2w` composition `c(p(y))`:
    if `x` is the unique index with `p⁻¹(x) = y`, then `c(x) = c(p(y))` and `p(x) = p(p(y))`. -/
theorem vpermi2w_cycle_min_equiv {α β : Type} (p pinv : α → α) (c : α → β)
    (h_left : ∀ x, p (pinv x) = x)
    (x y : α) (hkey : pinv x = y) :
    c x = c (p y) ∧ p x = p (p y) := by
  have hx : x = p y := by rw [← hkey, h_left]
  exact ⟨congrArg c hx, congrArg p hx⟩

/-- Pairwise cswap equivalence for the final `L` permutation in `controlbits`:
    `L(2k) = 2k + lk` and `L(2k+1) = (2k + lk) ^^^ 1` permutes only within `{2k, 2k+1}`. -/
def pairL (lk : Bool) (b : Bool) : Bool := b ^^ lk

theorem pairL_invol (lk b : Bool) : pairL lk (pairL lk b) = b := by
  cases lk <;> cases b <;> rfl

theorem pairwise_cswap_L_equiv {α : Type} (f0 f1 : α) (lk : Bool) :
    (let f := fun b => if b then f1 else f0
     (f (pairL lk false), f (pairL lk true))) =
    (if lk then (f1, f0) else (f0, f1)) := by
  cases lk <;> rfl

/-! ## Part 2: CT-M4RI (`k = 5`, `vpermi2d`) Table Construction & Block Elimination -/

/-- Exact GF(2) 5-row linear combination selected by a 5-bit index `idx < 32`. -/
def m4riLinear {w : Nat} (p : Fin 5 → BitVec w) (idx : Fin 32) : BitVec w :=
  (if (idx.val >>> 0) &&& 1 == 1 then p 0 else 0) ^^^
  (if (idx.val >>> 1) &&& 1 == 1 then p 1 else 0) ^^^
  (if (idx.val >>> 2) &&& 1 == 1 then p 2 else 0) ^^^
  (if (idx.val >>> 3) &&& 1 == 1 then p 3 else 0) ^^^
  (if (idx.val >>> 4) &&& 1 == 1 then p 4 else 0)

/-- Our 7-instruction AVX-512 table builder `(T_lo, T_hi)` modeled on lanes `idx ∈ Fin 32`:
    `v0 = p0 & mask_AAAA`, `v1 = p1 & mask_CCCC`, `v2 = p2 & mask_F0F0`,
    `v3 = p3 & mask_FF00`, `lo = vpternlog(v0,v1,v2,0x96) ^ v3`, `hi = lo ^ p4`. -/
def m4riTableAvx512 {w : Nat} (p : Fin 5 → BitVec w) (idx : Fin 32) : BitVec w :=
  let lane : Nat := idx.val % 16
  let v0 : BitVec w := if (0xAAAA >>> lane) &&& 1 == 1 then p 0 else 0
  let v1 : BitVec w := if (0xCCCC >>> lane) &&& 1 == 1 then p 1 else 0
  let v2 : BitVec w := if (0xF0F0 >>> lane) &&& 1 == 1 then p 2 else 0
  let v3 : BitVec w := if (0xFF00 >>> lane) &&& 1 == 1 then p 3 else 0
  let lo : BitVec w := (v0 ^^^ v1 ^^^ v2) ^^^ v3
  if idx.val < 16 then lo else lo ^^^ p 4

private theorem mask_bit_0 (idx : Fin 32) :
    (((0xAAAA >>> (idx.val % 16)) &&& 1) == 1) = (((idx.val >>> 0) &&& 1) == 1) := by
  revert idx; decide

private theorem mask_bit_1 (idx : Fin 32) :
    (((0xCCCC >>> (idx.val % 16)) &&& 1) == 1) = (((idx.val >>> 1) &&& 1) == 1) := by
  revert idx; decide

private theorem mask_bit_2 (idx : Fin 32) :
    (((0xF0F0 >>> (idx.val % 16)) &&& 1) == 1) = (((idx.val >>> 2) &&& 1) == 1) := by
  revert idx; decide

private theorem mask_bit_3 (idx : Fin 32) :
    (((0xFF00 >>> (idx.val % 16)) &&& 1) == 1) = (((idx.val >>> 3) &&& 1) == 1) := by
  revert idx; decide

private theorem mask_bit_4 (idx : Fin 32) :
    decide (idx.val ≥ 16) = (((idx.val >>> 4) &&& 1) == 1) := by
  revert idx; decide

/-- The 7-instruction AVX-512 table builder matches the exact GF(2) linear combination for all 32 indices. -/
theorem m4riTableAvx512_eq_linear {w : Nat} (p : Fin 5 → BitVec w) (idx : Fin 32) :
    m4riTableAvx512 p idx = m4riLinear p idx := by
  unfold m4riTableAvx512 m4riLinear
  dsimp only
  rw [mask_bit_0 idx, mask_bit_1 idx, mask_bit_2 idx, mask_bit_3 idx]
  have h4 := mask_bit_4 idx
  by_cases hlt : idx.val < 16
  · have hge : ¬ (idx.val ≥ 16) := by omega
    have hb4 : (((idx.val >>> 4) &&& 1) == 1) = false := by
      rw [← h4]; exact decide_eq_false hge
    rw [hb4]; simp [hlt]
  · have hge : idx.val ≥ 16 := by omega
    have hb4 : (((idx.val >>> 4) &&& 1) == 1) = true := by
      rw [← h4]; exact decide_eq_true hge
    rw [hb4]; simp [hlt]

/-- Branchless zero-index invariant: `T[0] = 0` so masking pivot rows' lookup index to `0` preserves them. -/
theorem m4riTableAvx512_zero {w : Nat} (p : Fin 5 → BitVec w) :
    m4riTableAvx512 p ⟨0, by decide⟩ = 0 := by
  rw [m4riTableAvx512_eq_linear]
  simp [m4riLinear]

private theorem bv5_xor_self_cancel (x : BitVec 5) :
    let e : Fin 5 → BitVec 5 := fun j => BitVec.ofNat 5 (1 <<< j.val)
    x ^^^ m4riLinear e ⟨x.toNat, x.isLt⟩ = 0 := by
  revert x; decide

/-- CT-M4RI Block Elimination Soundness:
    If the 5 pivot rows `P*` have identity matrix `I_5` on columns `[b, b+5)`, then:
    (a) For any non-pivot row `r` with 5-bit slice `s`, `r ^^^ T[s]` has all 5 pivot columns zeroed.
    (b) For any pivot row masked to index `0`, `r ^^^ T[0] = r` (preserved unchanged). -/
theorem ct_m4ri_block_elim_correct (s : BitVec 5) (isPivot : Bool) :
    let e : Fin 5 → BitVec 5 := fun j => BitVec.ofNat 5 (1 <<< j.val)
    let idx : Fin 32 := if isPivot then ⟨0, by decide⟩ else ⟨s.toNat, s.isLt⟩
    let out : BitVec 5 := s ^^^ m4riTableAvx512 e idx
    (isPivot = false → out = 0) ∧ (isPivot = true → out = s) := by
  intro e idx out
  constructor
  · intro h
    simp only [out, idx, h, Bool.false_eq_true, ↓reduceIte]
    rw [m4riTableAvx512_eq_linear]
    exact bv5_xor_self_cancel s
  · intro h
    simp only [out, idx, h, ↓reduceIte]
    rw [m4riTableAvx512_zero]
    simp

/-! ## Part 3: Sort-Free `w = 7` (128-Element, 4-ZMM) Controlbits Schedule -/

theorem low6_lt (idx : Fin 128) : (idx.val &&& 63) < 64 := by
  revert idx; decide

/-- Model of 4-ZMM 128-element `u16` table lookup via two `vpermi2w` instructions
    (low 6 bits select within 64-entry half) and `vpblendmw` on bit 6 (`idx &&& 64 != 0`). -/
def perm128Avx512 {α : Type} (t : Fin 128 → α) (idx : Fin 128) : α :=
  let low6 : Nat := idx.val &&& 63
  let h6 : low6 < 64 := low6_lt idx
  let lo : α := t ⟨low6, by omega⟩
  let hi : α := t ⟨64 + low6, by omega⟩
  if (idx.val &&& 64) != 0 then hi else lo

private theorem idx128_low6_split (idx : Fin 128) :
    (idx.val &&& 64 = 0 → (idx.val &&& 63) = idx.val) ∧
    (idx.val &&& 64 ≠ 0 → 64 + (idx.val &&& 63) = idx.val) := by
  revert idx; decide

/-- 4-ZMM `vpermi2w` + `vpblendmw` lookup is pointwise exact for all 128 indices. -/
theorem perm128Avx512_eq {α : Type} (t : Fin 128 → α) (idx : Fin 128) :
    perm128Avx512 t idx = t idx := by
  unfold perm128Avx512
  dsimp only
  have ⟨h0, h1⟩ := idx128_low6_split idx
  by_cases hb : (idx.val &&& 64) = 0
  · have hne : ((idx.val &&& 64) != 0) = false := by simp [hb]
    rw [hne]; simp only [Bool.false_eq_true, ↓reduceIte]
    exact congrArg t (Fin.ext (h0 hb))
  · have hne : ((idx.val &&& 64) != 0) = true := by simp [hb]
    rw [hne]; simp only [↓reduceIte]
    exact congrArg t (Fin.ext (h1 hb))

/-- Exact minimum over the first `m` iterates `f^[0](y), ..., f^[m-1](y)` (for `m ≥ 1`). -/
def orbitMin (f : Nat → Nat) : Nat → Nat → Nat
  | 0,     y => y
  | m + 1, y => min (orbitMin f m y) (iterFn f (m + 1) y)

theorem orbitMin_split (f : Nat → Nat) (a b : Nat) (y : Nat) :
    min (orbitMin f a y) (orbitMin f b (iterFn f (a + 1) y)) =
    orbitMin f (a + 1 + b) y := by
  induction b with
  | zero =>
    simp only [orbitMin]
  | succ k ih =>
    have hstep : iterFn f (k + 1) (iterFn f (a + 1) y) = iterFn f (a + 1 + k + 1) y := by
      rw [← iterFn_add]
      congr 1; omega
    simp only [orbitMin, hstep]
    rw [← Nat.min_assoc, ih]
    rfl

/-- In-register cycle-min doubling recurrence after `d` iterations (`c₀(y) = min(y, pbar(y))`,
    `p₀ = pbar²`, `c_{d+1}(y) = min(c_d(y), c_d(p_d(y)))`, `p_{d+1} = p_d ∘ p_d`). -/
def dblC (pbar : Nat → Nat) : Nat → Nat → Nat
  | 0,     y => min y (pbar y)
  | d + 1, y => min (dblC pbar d y) (dblC pbar d (iterFn pbar (2 ^ (d + 1)) y))

theorem dblC_eq_orbitMin (pbar : Nat → Nat) (d : Nat) (y : Nat) :
    dblC pbar d y = orbitMin pbar (2 ^ (d + 1) - 1) y := by
  induction d generalizing y with
  | zero =>
    simp [dblC, orbitMin, iterFn]
  | succ k ih =>
    simp only [dblC, ih]
    have hge : 1 ≤ 2 ^ (k + 1) := Nat.one_le_two_pow
    have hpow : (2 ^ (k + 1) - 1) + 1 = 2 ^ (k + 1) := by omega
    have hsum : 2 ^ (k + 1) + (2 ^ (k + 1) - 1) = 2 ^ (k + 2) - 1 := by
      have h2 : 2 ^ (k + 2) = 2 ^ (k + 1) + 2 ^ (k + 1) := by
        rw [Nat.pow_succ]; omega
      omega
    have hs := orbitMin_split pbar (2 ^ (k + 1) - 1) (2 ^ (k + 1) - 1) y
    rw [hpow] at hs
    rw [hs, hsum]

/-- For `w = 7`, 5 doubling iterations (`d = 5`) compute the exact minimum over all
    `2^6 = 64` iterates `{0, ..., 63}`, matching the `n / 2 = 64` cycle-length bound. -/
theorem w7_doubling_schedule_exact (pbar : Nat → Nat) (y : Nat) :
    dblC pbar 5 y = orbitMin pbar 63 y := by
  simpa using dblC_eq_orbitMin pbar 5 y

/-- `w = 7` → `2 × w = 6` bit-interleaving schedule:
    scattering `interleave(top, bot)` at stride `step` places `top[j]` at `2j·step`
    and `bot[j]` at `(2j+1)·step`, matching recursive `w = 6` child emissions at stride `2·step`. -/
def interleaveBit (top bot : Fin 32 → Bool) (k : Fin 64) : Bool :=
  if k.val % 2 == 0 then top ⟨k.val / 2, by omega⟩ else bot ⟨k.val / 2, by omega⟩

theorem w7_interleave_layer_equiv (top bot : Fin 32 → Bool) (pos step : Nat) (j : Fin 32) :
    interleaveBit top bot ⟨2 * j.val, by omega⟩ = top j ∧
    interleaveBit top bot ⟨2 * j.val + 1, by omega⟩ = bot j ∧
    pos + (2 * j.val) * step = pos + j.val * (2 * step) ∧
    pos + (2 * j.val + 1) * step = (pos + step) + j.val * (2 * step) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold interleaveBit; simp [Nat.mul_mod_right]
  · unfold interleaveBit
    have hmod : (2 * j.val + 1) % 2 = 1 := by omega
    have hdiv : (2 * j.val + 1) / 2 = j.val := by omega
    simp [hmod, hdiv]
  · grind
  · grind

/-- Port-balanced `k = 5 + 5 + 1` M4RM accumulation identity:
    fusing Port-0 `vpternlogd 0x78` (`acc ^ (mask10 & p10)`) with two Port-5 `vpermi2d`
    table lookups via `vpternlogd 0x96` (`^`) equals the exact 11-column GF(2) dot-XOR. -/
theorem m4rm_k551_exact {w : Nat} (acc : BitVec w)
    (pa pb : Fin 5 → BitVec w) (p10 : BitVec w)
    (ixa ixb : Fin 32) (b10 : Bool) :
    let m10 : BitVec w := if b10 then ~~~(0 : BitVec w) else 0
    (acc ^^^ (m10 &&& p10)) ^^^ m4riTableAvx512 pa ixa ^^^ m4riTableAvx512 pb ixb =
    acc ^^^ (if b10 then p10 else 0) ^^^ m4riLinear pa ixa ^^^ m4riLinear pb ixb := by
  cases b10 <;> simp [m4riTableAvx512_eq_linear]

end McElieceAvx512
