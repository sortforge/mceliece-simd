module

@[expose] public section

namespace BenesRadix4

/-!
# Radix-4 Fused Dual-Layer Beneš Network & Controlbits Equivalence Proofs

Machine-checked algebraic proofs supporting `supercop_kem/common/mceliece_controlbits_avx512.h` and abstract Radix-4 Beneš schedules:
1. `vpternlogq` (`0xD8` mux and `0x28`/`0x96` XOR-AND-XOR) bit-exactness on `BitVec 64`.
2. Equivalence of the Radix-4 fused 4-way crossbar (`radix4Asc`, `radix4Desc`) to two
   sequential Radix-2 conditional-swap layers for all 16 4-bit control nibbles `(a0, a1, b0, b1)`
   over arbitrary element type `α` and over 64-bit SIMD words (`BitVec 64`).
3. Exact invertibility of Radix-4 pairs and full Beneš layer schedules (including `m=12` 23→12
   and `m=13` 25→13 fused schedules and palindrome reverse application `rev=1`).
4. Controlbits identities: conjugate inverse `p⁻¹(x) = p(x ⊕ 1) ⊕ 1` preserved under all
   squarings `p^(2^k)`, and `O(n)` pairwise-cswap equivalence of the final `L` permutation pass.
-/

/-- Radix-2 conditional swap of two elements controlled by `c`. -/
def cswap {α : Type} (a b : α) (c : Bool) : α × α :=
  if c then (b, a) else (a, b)

theorem cswap_involutive {α : Type} (a b : α) (c : Bool) :
    let p := cswap a b c
    cswap p.1 p.2 c = (a, b) := by
  cases c <;> rfl

/-- First Radix-2 layer on a 4-tuple: stride-1 swaps `(x0,x1)` by `a0` and `(x2,x3)` by `a1`. -/
def layerLo {α : Type} (x : α × α × α × α) (a0 a1 : Bool) : α × α × α × α :=
  let (u0, u1) := cswap x.1 x.2.1 a0
  let (u2, u3) := cswap x.2.2.1 x.2.2.2 a1
  (u0, u1, u2, u3)

/-- Second Radix-2 layer on a 4-tuple: stride-2 swaps `(x0,x2)` by `b0` and `(x1,x3)` by `b1`. -/
def layerHi {α : Type} (x : α × α × α × α) (b0 b1 : Bool) : α × α × α × α :=
  let (y0, y2) := cswap x.1 x.2.2.1 b0
  let (y1, y3) := cswap x.2.1 x.2.2.2 b1
  (y0, y1, y2, y3)

/-- Two sequential Radix-2 layers in ascending stride order `(2^s, 2^(s+1))`. -/
def seqAsc {α : Type} (x : α × α × α × α) (a0 a1 b0 b1 : Bool) : α × α × α × α :=
  layerHi (layerLo x a0 a1) b0 b1

/-- Two sequential Radix-2 layers in descending stride order `(2^(s+1), 2^s)`. -/
def seqDesc {α : Type} (x : α × α × α × α) (b0 b1 a0 a1 : Bool) : α × α × α × α :=
  layerLo (layerHi x b0 b1) a0 a1

/-- 4-way multiplexer selected by `(hi, lo)`. -/
def mux4 {α : Type} (x : α × α × α × α) (hi lo : Bool) : α :=
  if hi then (if lo then x.2.2.2 else x.2.2.1)
  else (if lo then x.2.1 else x.1)

/-- Radix-4 fused 4-way crossbar for ascending stride pair `(2^s, 2^(s+1))`. -/
def radix4Asc {α : Type} (x : α × α × α × α) (a0 a1 b0 b1 : Bool) : α × α × α × α :=
  let y0 := mux4 x b0 (if b0 then a1 else a0)
  let y1 := mux4 x b1 (if b1 then !a1 else !a0)
  let y2 := mux4 x (!b0) (if b0 then a0 else a1)
  let y3 := mux4 x (!b1) (if b1 then !a0 else !a1)
  (y0, y1, y2, y3)

/-- Radix-4 fused 4-way crossbar for descending stride pair `(2^(s+1), 2^s)`. -/
def radix4Desc {α : Type} (x : α × α × α × α) (b0 b1 a0 a1 : Bool) : α × α × α × α :=
  let y0 := mux4 x (if a0 then b1 else b0) a0
  let y1 := mux4 x (if a0 then b0 else b1) (!a0)
  let y2 := mux4 x (if a1 then !b1 else !b0) a1
  let y3 := mux4 x (if a1 then !b0 else !b1) (!a1)
  (y0, y1, y2, y3)

/-- Main theorem (ascending): Radix-4 fused 4-way crossbar equals two sequential Radix-2 layers
    for all 16 4-bit control nibbles `(a0, a1, b0, b1)`. -/
theorem radix4Asc_eq_seqAsc {α : Type} (x : α × α × α × α) (a0 a1 b0 b1 : Bool) :
    radix4Asc x a0 a1 b0 b1 = seqAsc x a0 a1 b0 b1 := by
  cases a0 <;> cases a1 <;> cases b0 <;> cases b1 <;> rfl

/-- Main theorem (descending): Radix-4 fused 4-way crossbar equals two sequential Radix-2 layers
    in reverse order for all 16 4-bit control nibbles `(b0, b1, a0, a1)`. -/
theorem radix4Desc_eq_seqDesc {α : Type} (x : α × α × α × α) (b0 b1 a0 a1 : Bool) :
    radix4Desc x b0 b1 a0 a1 = seqDesc x b0 b1 a0 a1 := by
  cases b0 <;> cases b1 <;> cases a0 <;> cases a1 <;> rfl

/-- Exact invertibility: `radix4Desc` with `(b0,b1,a0,a1)` inverts `radix4Asc` with `(a0,a1,b0,b1)`. -/
theorem radix4Desc_radix4Asc {α : Type} (x : α × α × α × α) (a0 a1 b0 b1 : Bool) :
    radix4Desc (radix4Asc x a0 a1 b0 b1) b0 b1 a0 a1 = x := by
  cases a0 <;> cases a1 <;> cases b0 <;> cases b1 <;> rfl

/-- Exact invertibility in the opposite direction. -/
theorem radix4Asc_radix4Desc {α : Type} (x : α × α × α × α) (b0 b1 a0 a1 : Bool) :
    radix4Asc (radix4Desc x b0 b1 a0 a1) a0 a1 b0 b1 = x := by
  cases b0 <;> cases b1 <;> cases a0 <;> cases a1 <;> rfl

/-- Bitwise `vpternlogq` with `imm8 = 0xD8`: `(a &&& ~~~c) ||| (b &&& c)`. -/
def ternlogD8 (a b c : BitVec 64) : BitVec 64 :=
  (a &&& ~~~c) ||| (b &&& c)

/-- Bitwise `vpternlogq` with `imm8 = 0x28`: `(a ^^^ b) &&& c`. -/
def ternlog28 (a b c : BitVec 64) : BitVec 64 :=
  (a ^^^ b) &&& c

/-- Bitwise `vpternlogq` with `imm8 = 0x96`: `a ^^^ b ^^^ c`. -/
def ternlog96 (a b c : BitVec 64) : BitVec 64 :=
  a ^^^ b ^^^ c

/-- AVX-512 `vpternlogq 0xD8` implements exact bit-parallel conditional swap. -/
theorem ternlogD8_cswap_bit (a b c : BitVec 64) (i : Nat) (hi : i < 64) :
    ((ternlogD8 a b c)[i], (ternlogD8 b a c)[i]) = cswap a[i] b[i] c[i] := by
  unfold ternlogD8 cswap
  simp only [BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_not]
  cases a[i] <;> cases b[i] <;> cases c[i] <;> rfl

/-- AVX-512 `vpternlogq 0x28` + XOR implements the same bit-parallel conditional swap. -/
theorem ternlog28_cswap_bit (a b c : BitVec 64) (i : Nat) (hi : i < 64) :
    let d := ternlog28 a b c
    ((a ^^^ d)[i], (b ^^^ d)[i]) = cswap a[i] b[i] c[i] := by
  unfold ternlog28 cswap
  simp only [BitVec.getElem_xor, BitVec.getElem_and]
  cases a[i] <;> cases b[i] <;> cases c[i] <;> rfl

/-- Bit-parallel Radix-4 `vpternlogq 0xD8` 4-word butterfly matches per-bit `radix4Asc`. -/
def radix4AscWord (x0 x1 x2 x3 a0 a1 b0 b1 : BitVec 64) :
    BitVec 64 × BitVec 64 × BitVec 64 × BitVec 64 :=
  let u0 := ternlogD8 x0 x1 a0
  let u1 := ternlogD8 x1 x0 a0
  let u2 := ternlogD8 x2 x3 a1
  let u3 := ternlogD8 x3 x2 a1
  (ternlogD8 u0 u2 b0, ternlogD8 u1 u3 b1, ternlogD8 u2 u0 b0, ternlogD8 u3 u1 b1)

theorem radix4AscWord_bit (x0 x1 x2 x3 a0 a1 b0 b1 : BitVec 64) (i : Nat) (hi : i < 64) :
    let r := radix4AscWord x0 x1 x2 x3 a0 a1 b0 b1
    (r.1[i], r.2.1[i], r.2.2.1[i], r.2.2.2[i]) =
      radix4Asc (x0[i], x1[i], x2[i], x3[i]) a0[i] a1[i] b0[i] b1[i] := by
  rw [radix4Asc_eq_seqAsc]
  unfold radix4AscWord seqAsc layerHi layerLo ternlogD8 cswap
  simp only [BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_not]
  cases a0[i] <;> cases a1[i] <;> cases b0[i] <;> cases b1[i] <;>
    cases x0[i] <;> cases x1[i] <;> cases x2[i] <;> cases x3[i] <;> rfl

/-- Intra-word shift-and-`vpternlogq` (`0x28` + `0x96`) step for stride `sh = 2^s` (`s <= 5`):
    when `m` has control bits only at lower-half positions (`(j &&& sh) == 0`),
    `z' = z ^^^ d ^^^ (d <<< sh)` where `d = (z ^^^ (z >>> sh)) &&& m` swaps each bit pair
    `(j, j + sh)` controlled by `m[j]`. -/
def intraWordLayer (z m : BitVec 64) (sh : Nat) : BitVec 64 :=
  let d := ternlog28 z (z >>> sh) m
  ternlog96 z d (d <<< sh)

theorem intraWordLayer_pair (z m : BitVec 64) (sh j : Nat)
    (hsh : 0 < sh) (hj : j + sh < 64)
    (hlo : j < sh ∨ m[j - sh]'(by omega) = false)
    (hhi : m[j + sh]'hj = false) :
    ((intraWordLayer z m sh)[j]'(by omega), (intraWordLayer z m sh)[j + sh]'hj) =
      cswap (z[j]'(by omega)) (z[j + sh]'hj) (m[j]'(by omega)) := by
  unfold intraWordLayer ternlog96 ternlog28 cswap
  have hsh_lo : (((z ^^^ (z >>> sh)) &&& m) <<< sh)[j]'(by omega) = false := by
    rw [BitVec.getElem_shiftLeft]
    by_cases hlt : j < sh
    · simp [hlt]
    · have hm : m[j - sh]'(by omega) = false := hlo.resolve_left hlt
      simp [hlt, hm]
  have hsh_hi : ((z ^^^ (z >>> sh)) &&& m)[j + sh]'hj = false := by
    simp [hhi]
  have hsh_hi2 : (((z ^^^ (z >>> sh)) &&& m) <<< sh)[j + sh]'hj =
      ((z[j]'(by omega) ^^ z[j + sh]'hj) && m[j]'(by omega)) := by
    rw [BitVec.getElem_shiftLeft]
    have hge : ¬ (j + sh < sh) := by omega
    have hsub : j + sh - sh = j := by omega
    simp only [hge, decide_false, Bool.not_false, Bool.true_and, hsub,
      BitVec.getElem_and, BitVec.getElem_xor, BitVec.getElem_ushiftRight]
    have hcomm : sh + j = j + sh := Nat.add_comm sh j
    simp [hcomm, hj]
  have hsh_lo2 : ((z ^^^ (z >>> sh)) &&& m)[j]'(by omega) =
      ((z[j]'(by omega) ^^ z[j + sh]'hj) && m[j]'(by omega)) := by
    simp only [BitVec.getElem_and, BitVec.getElem_xor, BitVec.getElem_ushiftRight]
    have hcomm : sh + j = j + sh := Nat.add_comm sh j
    simp [hcomm, hj]
  simp only [BitVec.getElem_xor]
  rw [hsh_lo, hsh_hi, hsh_hi2, hsh_lo2]
  cases z[j]'(by omega) <;> cases z[j + sh]'hj <;> cases m[j]'(by omega) <;> rfl

/-- Generic Beneš layer sequence application: list of involutive layer functions. -/
def applyLayers {α : Type} : List (α → α) → α → α
  | [], x => x
  | f :: fs, x => applyLayers fs (f x)

theorem applyLayers_append {α : Type} (l1 l2 : List (α → α)) (x : α) :
    applyLayers (l1 ++ l2) x = applyLayers l2 (applyLayers l1 x) := by
  induction l1 generalizing x with
  | nil => rfl
  | cons f fs ih => exact ih (f x)

/-- Reversing a list of involutive layers produces the exact inverse permutation. -/
theorem applyLayers_reverse_inv {α : Type} (ls : List (α → α))
    (hinv : ∀ f ∈ ls, ∀ x, f (f x) = x) (x : α) :
    applyLayers ls.reverse (applyLayers ls x) = x := by
  induction ls generalizing x with
  | nil => rfl
  | cons f fs ih =>
    rw [List.reverse_cons, applyLayers_append]
    simp only [applyLayers]
    rw [ih (fun g hg => hinv g (List.mem_cons_of_mem f hg)) (f x)]
    exact hinv f (List.mem_cons_self ..) x

/-- Fusing consecutive pairs in a layer list preserves exact output while halving passes
    (`(2m-1) → m` passes: 23 → 12 for `m=12`, 25 → 13 for `m=13`). -/
def fusePairs {α : Type} : List (α → α) → List (α → α)
  | [] => []
  | [f] => [f]
  | f :: g :: rest => (fun x => g (f x)) :: fusePairs rest

theorem applyLayers_fusePairs {α : Type} (ls : List (α → α)) (x : α) :
    applyLayers (fusePairs ls) x = applyLayers ls x := by
  match ls with
  | [] => simp [fusePairs]
  | [_] => simp [fusePairs]
  | f :: g :: rest =>
    simp only [fusePairs, applyLayers]
    exact applyLayers_fusePairs rest (g (f x))

theorem fusePairs_length {α : Type} (ls : List (α → α)) :
    (fusePairs ls).length = (ls.length + 1) / 2 := by
  match ls with
  | [] => simp [fusePairs]
  | [_] => simp [fusePairs]
  | _ :: _ :: rest =>
    simp only [fusePairs, List.length_cons]
    have ih := fusePairs_length rest
    omega

theorem fused_passes_m12 {α : Type} (ls : List (α → α)) (h : ls.length = 23) :
    (fusePairs ls).length = 12 := by
  rw [fusePairs_length, h]

theorem fused_passes_m13 {α : Type} (ls : List (α → α)) (h : ls.length = 25) :
    (fusePairs ls).length = 13 := by
  rw [fusePairs_length, h]

/-! ### Controlbits Algebraic Identities -/

/-- Conjugate-inverse property of `pibar`: for any bijection `pi` with inverse `piInv`,
    if `p (pi y ^^^ 1) = pi (y ^^^ 1)`, then `p` satisfies `p (p (x ^^^ 1) ^^^ 1) = x`,
    i.e. `p⁻¹(x) = p(x ⊕ 1) ⊕ 1` (eliminating every `p⁻¹` sort). -/
theorem pibar_conjugate_inv {n : Nat} (pi piInv p : BitVec n → BitVec n)
    (hbi : ∀ x, pi (piInv x) = x)
    (hp : ∀ y, p (pi y ^^^ 1#n) = pi (y ^^^ 1#n)) (x : BitVec n) :
    p (p (x ^^^ 1#n) ^^^ 1#n) = x := by
  have hx : x ^^^ 1#n = pi (piInv x) ^^^ 1#n := by rw [hbi]
  rw [hx, hp (piInv x), hp (piInv x ^^^ 1#n)]
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero, hbi]

/-- Any map `q` satisfying `q (q (x ^^^ 1) ^^^ 1) = x` preserves this conjugate-inverse
    property under squaring `q²(x) = q (q x)`, hence across all pointer-jumping rounds. -/
theorem sq_preserves_conjugate_inv {n : Nat} (q : BitVec n → BitVec n)
    (hq : ∀ x, q (q (x ^^^ 1#n) ^^^ 1#n) = x) (x : BitVec n) :
    q (q (q (q (x ^^^ 1#n)) ^^^ 1#n)) = x := by
  have h1 := hq (q (x ^^^ 1#n) ^^^ 1#n)
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero] at h1
  rw [h1, hq x]

/-- `O(n)` pairwise-cswap equivalence of the final `L` pass in `controlbitsfrompermutation`:
    mapping `(2k, 2k+1)` through `L(2k) = 2k + lk, L(2k+1) = 2k + (1 - lk)` equals
    `cswap(v0, v1, lk)`. -/
theorem pairwise_L_cswap {α : Type} (v0 v1 : α) (lk : Bool) :
    (if lk then v1 else v0, if lk then v0 else v1) = cswap v0 v1 lk := by
  cases lk <;> rfl

end BenesRadix4
