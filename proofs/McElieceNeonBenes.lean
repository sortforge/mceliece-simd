module
@[expose] public section
namespace McElieceNeonBenes

abbrev BitVecState := Nat → Bool
abbrev LayerBits := Nat → Bool
abbrev BenesBits := Nat → LayerBits

/-- Canonical DJB butterfly pair index obtained by deleting bit `s` from `i`. -/
def pairIdx (s i : Nat) : Nat := ((i >>> (s + 1)) <<< s) ||| (i &&& ((1 <<< s) - 1))

/-- Canonical DJB Benes butterfly layer at stage `s` (stride `2^s`). -/
def djbLayer (s : Nat) (cb : LayerBits) (r : BitVecState) : BitVecState :=
  fun i => if cb (pairIdx s i) then r (i ^^^ (1 <<< s)) else r i

def stageOfLayer (w idx : Nat) : Nat := if idx < w then idx else 2 * w - 2 - idx
def layerIdx (w : Nat) (rev : Bool) (idx : Nat) : Nat := if rev then 2 * w - 2 - idx else idx
def applySchedule (sched : List (Nat × Nat)) (bits : BenesBits) (r : BitVecState) : BitVecState :=
  sched.foldl (fun acc p => djbLayer p.1 (bits p.2) acc) r

/-- Standard DJB sequential `(2w - 1)`-layer Benes schedule (`23` for `w=12`, `25` for `w=13`). -/
def djbSchedule (w : Nat) (rev : Bool) : List (Nat × Nat) :=
  (List.range (2 * w - 1)).map fun idx => (stageOfLayer w idx, layerIdx w rev idx)

/-- Standard DJB `apply_benes` for `n = 2^w` bits. -/
def djbApplyBenes (w : Nat) (r : BitVecState) (bits : BenesBits) (rev : Bool) : BitVecState :=
  applySchedule (djbSchedule w rev) bits r

private theorem pairIdx_xor_self (s i : Nat) : pairIdx s (i ^^^ (1 <<< s)) = pairIdx s i := by
  apply Nat.eq_of_testBit_eq; intro k
  simp only [pairIdx, Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_shiftRight,
    Nat.testBit_and, Nat.testBit_xor, Nat.testBit_two_pow, Nat.one_shiftLeft]
  by_cases hk : k < s
  · simp [hk, show ¬ (s ≤ k) by omega, show s ≠ k by omega]
  · simp [hk, Nat.testBit_two_pow_sub_one, show s ≠ s + 1 + (k - s) by omega]
private theorem xor_two_pow_involution (s i : Nat) : (i ^^^ (1 <<< s)) ^^^ (1 <<< s) = i := by
  apply Nat.eq_of_testBit_eq; intro k; simp [Nat.testBit_xor]
theorem djbLayer_involution (s : Nat) (cb : LayerBits) (r : BitVecState) :
    djbLayer s cb (djbLayer s cb r) = r := by
  funext i; simp only [djbLayer, pairIdx_xor_self]
  cases cb (pairIdx s i) <;> simp [xor_two_pow_involution]
private theorem applySchedule_append (xs ys : List (Nat × Nat)) (bits : BenesBits) (r : BitVecState) :
    applySchedule (xs ++ ys) bits r = applySchedule ys bits (applySchedule xs bits r) := by
  simp [applySchedule, List.foldl_append]
private theorem applySchedule_reverse_cancel (sched : List (Nat × Nat)) (bits : BenesBits)
    (r : BitVecState) : applySchedule sched.reverse bits (applySchedule sched bits r) = r := by
  induction sched generalizing r with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.reverse_cons, applySchedule, List.foldl_cons, List.foldl_append, List.foldl_nil] at ih ⊢
    rw [ih, djbLayer_involution]

/-! ### Intra-Q-register NEON lane operations (`s = 0..6`) -/

def tblS0 : Nat → Nat
  | 0 => 0x00 | 1 => 0x03 | 2 => 0x0C | 3 => 0x0F | 4 => 0x30 | 5 => 0x33 | 6 => 0x3C | 7 => 0x3F
  | 8 => 0xC0 | 9 => 0xC3 | 10 => 0xCC | 11 => 0xCF | 12 => 0xF0 | 13 => 0xF3 | 14 => 0xFC | _ => 0xFF
def tblS1 : Nat → Nat
  | 0 => 0x00 | 1 => 0x05 | 2 => 0x0A | 3 => 0x0F | 4 => 0x50 | 5 => 0x55 | 6 => 0x5A | 7 => 0x5F
  | 8 => 0xA0 | 9 => 0xA5 | 10 => 0xAA | 11 => 0xAF | 12 => 0xF0 | 13 => 0xF5 | 14 => 0xFA | _ => 0xFF
def nibbleVal (cb : LayerBits) (base : Nat) : Nat :=
  (if cb (base + 0) then 1 else 0) + (if cb (base + 1) then 2 else 0) +
  (if cb (base + 2) then 4 else 0) + (if cb (base + 3) then 8 else 0)

/-- Exact control-mask bit computed by NEON `LAYER_S0_PAIR`..`LAYER_S6_PAIR` at global bit `i`. -/
def neonIntraMask (s : Nat) (cb : LayerBits) (i : Nat) : Bool :=
  let pairBase := 128 * (i / 256); let u := i % 256
  match s with
  | 0 => Nat.testBit (tblS0 (nibbleVal cb (pairBase + 4 * (u / 8)))) (u % 8)
  | 1 => Nat.testBit (tblS1 (nibbleVal cb (pairBase + 4 * (u / 8)))) (u % 8)
  | 2 => cb (pairBase + 4 * (u / 8) + (u % 8 % 4))
  | 3 => cb (pairBase + 8 * (u / 8 / 2) + (u % 8))
  | 4 => cb (pairBase + 16 * (u / 32) + (u % 16))
  | 5 => cb (pairBase + 32 * (u / 64) + (u % 32))
  | _ => cb (pairBase + 64 * (u / 128) + (u % 64))

/-- Exact partner bit index swapped by NEON `LAYER_S0_PAIR`..`LAYER_S6_PAIR`. -/
def neonIntraPartner (s i : Nat) : Nat :=
  let pairBit := 256 * (i / 256); let u := i % 256
  match s with
  | 0 => pairBit + 8 * (u / 8) + (if u % 8 % 2 == 0 then u % 8 + 1 else u % 8 - 1)
  | 1 => pairBit + 8 * (u / 8) + (if u % 8 / 2 % 2 == 0 then u % 8 + 2 else u % 8 - 2)
  | 2 => pairBit + 8 * (u / 8) + (if u % 8 < 4 then u % 8 + 4 else u % 8 - 4)
  | 3 => pairBit + 8 * (if u / 8 % 2 == 0 then u / 8 + 1 else u / 8 - 1) + (u % 8)
  | 4 => pairBit + 16 * (if u / 16 % 2 == 0 then u / 16 + 1 else u / 16 - 1) + (u % 16)
  | 5 => pairBit + 32 * (if u / 32 % 2 == 0 then u / 32 + 1 else u / 32 - 1) + (u % 32)
  | _ => pairBit + 64 * (if u / 64 % 2 == 0 then u / 64 + 1 else u / 64 - 1) + (u % 64)

/-- Full NEON stage step: `LAYER_S0..S6_PAIR` for `s ≤ 6`, `CSWAP` (`vbsl`) for `s ≥ 7`. -/
def neonLayer (s : Nat) (cb : LayerBits) (r : BitVecState) : BitVecState :=
  if s ≤ 6 then fun i => if neonIntraMask s cb i then r (neonIntraPartner s i) else r i
  else djbLayer s cb r

private theorem tblS0_spec : ∀ (b0 b1 b2 b3 : Bool) (k : Fin 8),
    Nat.testBit (tblS0 ((if b0 then 1 else 0) + (if b1 then 2 else 0) + (if b2 then 4 else 0) + (if b3 then 8 else 0))) k.val =
    (if k.val / 2 = 0 then b0 else if k.val / 2 = 1 then b1 else if k.val / 2 = 2 then b2 else b3) := by decide
private theorem tblS1_spec : ∀ (b0 b1 b2 b3 : Bool) (k : Fin 8),
    Nat.testBit (tblS1 ((if b0 then 1 else 0) + (if b1 then 2 else 0) + (if b2 then 4 else 0) + (if b3 then 8 else 0))) k.val =
    (let idx := 2 * (k.val / 4) + (k.val % 2); if idx = 0 then b0 else if idx = 1 then b1 else if idx = 2 then b2 else b3) := by decide

private theorem pairIdx_eq_div_mod (s i : Nat) :
    pairIdx s i = (i / (2 ^ (s + 1))) * (2 ^ s) + i % (2 ^ s) := by
  rw [pairIdx, Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq, Nat.one_shiftLeft, Nat.and_two_pow_sub_one_eq_mod]
  have hlt : i % 2 ^ s < 2 ^ s := Nat.mod_lt _ (Nat.two_pow_pos s)
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_or, Nat.mul_comm (i / 2 ^ (s + 1)), Nat.testBit_two_pow_mul_add _ hlt,
    Nat.mul_comm (2 ^ s), ← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]
  by_cases hk : k < s
  · simp [hk, show ¬ (s ≤ k) by omega]
  · have hzero : Nat.testBit (i % 2 ^ s) k = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hlt (Nat.pow_le_pow_right (by decide) (by omega)))
    simp [hk, hzero, show s ≤ k by omega]

private theorem xor_two_pow_of_even (s i : Nat) (heven : (i / 2 ^ s) % 2 = 0) :
    i ^^^ (1 <<< s) = i + 2 ^ s := by
  have hlt : i % 2 ^ s < 2 ^ s := Nat.mod_lt i (Nat.two_pow_pos s)
  have hsplit : i = 2 ^ s * (i / 2 ^ s) + i % 2 ^ s := (Nat.div_add_mod i (2 ^ s)).symm
  have hsum : i + 2 ^ s = 2 ^ s * (i / 2 ^ s + 1) + i % 2 ^ s := by rw [Nat.mul_add, Nat.mul_one]; omega
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_xor, Nat.one_shiftLeft, Nat.testBit_two_pow, hsum, Nat.testBit_two_pow_mul_add _ hlt]
  by_cases hk : k < s
  · simp [hk, show s ≠ k by omega, Nat.testBit_mod_two_pow]
  · rw [ite_eq_right_iff.mpr (fun h => (hk h).elim)]
    have hdiv : Nat.testBit i k = Nat.testBit (i / 2 ^ s) (k - s) := by rw [Nat.testBit_div_two_pow]; congr 1; omega
    rw [hdiv]
    by_cases hks : k = s
    · subst hks; simp [Nat.testBit_zero, Nat.add_mod, heven]
    · rw [decide_eq_false (fun h => hks h.symm), Bool.xor_false]
      have hq : i / 2 ^ s + 1 = 2 ^ 1 * (i / 2 ^ s / 2) + 1 := by omega
      have hnot : ¬ (k - s < 1) := by omega
      rw [hq, Nat.testBit_two_pow_mul_add _ (by decide : 1 < 2 ^ 1), ite_eq_right_iff.mpr (fun h => (hnot h).elim)]
      have hd := @Nat.testBit_div_two_pow 1 (i / 2 ^ s) (k - s - 1)
      exact (by simpa [show (2 : Nat) ^ 1 = 2 from rfl, show (k - s - 1) + 1 = k - s by omega] using hd :
        (i / 2 ^ s / 2).testBit (k - s - 1) = (i / 2 ^ s).testBit (k - s)).symm

private theorem xor_two_pow_eq (s i : Nat) :
    i ^^^ (1 <<< s) = if (i / 2 ^ s) % 2 = 0 then i + 2 ^ s else i - 2 ^ s := by
  by_cases heven : (i / 2 ^ s) % 2 = 0
  · simp [heven, xor_two_pow_of_even s i heven]
  · simp only [heven, ↓reduceIte]
    have hpos := Nat.two_pow_pos s
    have hqge : 1 ≤ i / 2 ^ s := by generalize i / 2 ^ s = q at heven ⊢; omega
    have hmul := Nat.mul_le_mul_left (2 ^ s) hqge; have hdivmod := Nat.div_add_mod i (2 ^ s)
    have hge : 2 ^ s ≤ i := by omega
    have hsub : i - 2 ^ s = 2 ^ s * (i / 2 ^ s - 1) + i % 2 ^ s := by
      have : 2 ^ s * (i / 2 ^ s - 1) + 2 ^ s = 2 ^ s * (i / 2 ^ s) := by rw [← Nat.mul_add_one, Nat.sub_add_cancel hqge]
      omega
    have hj_even : ((i - 2 ^ s) / 2 ^ s) % 2 = 0 := by
      rw [hsub, Nat.mul_add_div hpos, Nat.div_eq_of_lt (Nat.mod_lt i hpos), Nat.add_zero]
      generalize i / 2 ^ s = q at heven hqge ⊢; omega
    have hj := xor_two_pow_of_even s (i - 2 ^ s) hj_even; rw [Nat.sub_add_cancel hge] at hj
    calc i ^^^ (1 <<< s) = (i - 2 ^ s ^^^ 1 <<< s) ^^^ 1 <<< s := by rw [hj]
      _ = i - 2 ^ s := xor_two_pow_involution s _

private theorem neonIntraPartner_eq_xor (s : Nat) (hs : s ≤ 6) (i : Nat) :
    neonIntraPartner s i = i ^^^ (1 <<< s) := by
  rw [xor_two_pow_eq]
  match s, hs with
  | 0, _ | 1, _ | 3, _ | 4, _ | 5, _ | 6, _ => simp only [neonIntraPartner, beq_iff_eq]; split <;> split <;> omega
  | 2, _ => simp only [neonIntraPartner]; split <;> split <;> omega

theorem neonIntraMask_eq_cb (s : Nat) (hs : s ≤ 6) (cb : LayerBits) (i : Nat) :
    neonIntraMask s cb i = cb (pairIdx s i) := by
  rw [pairIdx_eq_div_mod]
  match s, hs with
  | 0, _ =>
    simp only [neonIntraMask, nibbleVal]; rw [tblS0_spec _ _ _ _ ⟨i % 256 % 8, Nat.mod_lt _ (by decide)⟩]; dsimp only
    rw [show (2 : Nat) ^ (0 + 1) = 2 from rfl, show (2 : Nat) ^ 0 = 1 from rfl]; repeat' split
    all_goals (congr 1; omega)
  | 1, _ =>
    simp only [neonIntraMask, nibbleVal]; rw [tblS1_spec _ _ _ _ ⟨i % 256 % 8, Nat.mod_lt _ (by decide)⟩]; dsimp only
    rw [show (2 : Nat) ^ (1 + 1) = 4 from rfl, show (2 : Nat) ^ 1 = 2 from rfl]; repeat' split
    all_goals (congr 1; omega)
  | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ => simp only [neonIntraMask]; congr 1; omega

/-- Bit-exactness of every NEON stage (`s = 0..6` intra-Q-reg + `s ≥ 7` cswap) with `djbLayer`. -/
theorem neonLayer_eq_djbLayer (s : Nat) (cb : LayerBits) (r : BitVecState) :
    neonLayer s cb r = djbLayer s cb r := by
  unfold neonLayer; split
  · rename_i hs; funext i; simp only [djbLayer, neonIntraMask_eq_cb s hs, neonIntraPartner_eq_xor s hs]
  · rfl

/-! ### Disjoint-Block Fusion Theorem (Pass 1, Pass 2, Pass 3) -/

def maskedNeonLayer (blockOf : Nat → Nat) (b s : Nat) (cb : LayerBits) (r : BitVecState) : BitVecState :=
  fun i => if blockOf i = b then neonLayer s cb r i else r i
def applyBlockSchedule (blockOf : Nat → Nat) (b : Nat) (sched : List (Nat × Nat))
    (bits : BenesBits) (r : BitVecState) : BitVecState :=
  sched.foldl (fun acc p => maskedNeonLayer blockOf b p.1 (bits p.2) acc) r
def applyFusedBlocks (blockOf : Nat → Nat) (blocks : List Nat) (sched : List (Nat × Nat))
    (bits : BenesBits) (r : BitVecState) : BitVecState :=
  blocks.foldl (fun acc b => applyBlockSchedule blockOf b sched bits acc) r

private theorem applyBlockSchedule_outside (blockOf : Nat → Nat) (b : Nat) (sched : List (Nat × Nat))
    (bits : BenesBits) (r : BitVecState) (i : Nat) (hne : blockOf i ≠ b) :
    applyBlockSchedule blockOf b sched bits r i = r i := by
  induction sched generalizing r with
  | nil => rfl
  | cons p tl ih => simp only [applyBlockSchedule, List.foldl_cons] at *; rw [ih]; simp [maskedNeonLayer, hne]
private theorem applyBlockSchedule_inside (blockOf : Nat → Nat) (b : Nat) (sched : List (Nat × Nat))
    (hpres : ∀ p ∈ sched, ∀ j, blockOf (j ^^^ (1 <<< p.1)) = blockOf j)
    (bits : BenesBits) (r1 r2 : BitVecState) (heq : ∀ j, blockOf j = b → r1 j = r2 j) :
    ∀ j, blockOf j = b → applyBlockSchedule blockOf b sched bits r1 j = applySchedule sched bits r2 j := by
  induction sched generalizing r1 r2 with
  | nil => exact heq
  | cons p tl ih =>
    have hp := hpres p (List.mem_cons_self ..)
    intro j hj; simp only [applyBlockSchedule, applySchedule, List.foldl_cons]
    refine ih (fun q hq => hpres q (List.mem_cons_of_mem _ hq)) _ _ ?_ j hj
    intro k hk; simp only [maskedNeonLayer, hk, ↓reduceIte, neonLayer_eq_djbLayer, djbLayer]
    cases bits p.2 (pairIdx p.1 k)
    · exact heq k hk
    · exact heq (k ^^^ (1 <<< p.1)) (by rw [hp k, hk])
private theorem applySchedule_congr (N : Nat) (sched : List (Nat × Nat))
    (hclosed : ∀ p ∈ sched, ∀ x, x < N → (x ^^^ (1 <<< p.1)) < N)
    (bits : BenesBits) (r1 r2 : BitVecState) (heq : ∀ x, x < N → r1 x = r2 x) :
    ∀ x, x < N → applySchedule sched bits r1 x = applySchedule sched bits r2 x := by
  induction sched generalizing r1 r2 with
  | nil => exact heq
  | cons p tl ih =>
    intro x hx; simp only [applySchedule, List.foldl_cons]
    refine ih (fun q hq => hclosed q (List.mem_cons_of_mem _ hq)) _ _ ?_ x hx
    intro y hy; simp only [djbLayer]
    cases bits p.2 (pairIdx p.1 y)
    · exact heq y hy
    · exact heq _ (hclosed p (List.mem_cons_self ..) y hy)

/-- Core Disjoint-Block Fusion Theorem for Pass 1, Pass 2, and Pass 3. -/
theorem applyFusedBlocks_eq_on_domain (blockOf : Nat → Nat) (blocks : List Nat) (N : Nat)
    (sched : List (Nat × Nat)) (hpres : ∀ p ∈ sched, ∀ i, blockOf (i ^^^ (1 <<< p.1)) = blockOf i)
    (hcover : ∀ i, i < N → blockOf i ∈ blocks) (hnodup : blocks.Nodup)
    (hclosed : ∀ p ∈ sched, ∀ i, i < N → (i ^^^ (1 <<< p.1)) < N)
    (bits : BenesBits) (r1 r2 : BitVecState) (heq : ∀ i, i < N → r1 i = r2 i) :
    ∀ i, i < N → applyFusedBlocks blockOf blocks sched bits r1 i = applySchedule sched bits r2 i := by
  have hgen : ∀ (bs : List Nat) (st : BitVecState), bs.Nodup →
      (∀ i, blockOf i ∉ bs → applyFusedBlocks blockOf bs sched bits st i = st i) ∧
      (∀ i, blockOf i ∈ bs → (∀ j, blockOf j = blockOf i → st j = r1 j) →
        applyFusedBlocks blockOf bs sched bits st i = applySchedule sched bits r1 i) := by
    intro bs; induction bs with
    | nil => intro st _; exact ⟨fun _ _ => rfl, fun _ h => nomatch h⟩
    | cons b tl ih =>
      intro st hnd; rw [List.nodup_cons] at hnd
      have ⟨hOut, hIn⟩ := ih (applyBlockSchedule blockOf b sched bits st) hnd.2
      refine ⟨?_, ?_⟩
      · intro i hni; simp only [List.mem_cons, not_or] at hni
        change applyFusedBlocks blockOf tl sched bits (applyBlockSchedule blockOf b sched bits st) i = st i
        rw [hOut i hni.2, applyBlockSchedule_outside blockOf b sched bits st i hni.1]
      · intro i hi hst
        change applyFusedBlocks blockOf tl sched bits (applyBlockSchedule blockOf b sched bits st) i = _
        cases List.mem_cons.mp hi with
        | inl hEq =>
          rw [hOut i (hEq ▸ hnd.1)]
          exact applyBlockSchedule_inside blockOf b sched hpres bits st r1 (fun j hj => hst j (hj.trans hEq.symm)) i hEq
        | inr htl =>
          have hne : blockOf i ≠ b := fun h => hnd.1 (h ▸ htl)
          refine hIn i htl fun j hj => ?_
          rw [applyBlockSchedule_outside blockOf b sched bits st j (fun h => hne (hj.symm.trans h))]; exact hst j hj
  intro i hi; rw [(hgen blocks r1 hnodup).2 i (hcover i hi) (fun _ _ => rfl)]
  exact applySchedule_congr N sched hclosed bits r1 r2 heq i hi

/-! ### 3-Pass Zero-Transpose NEON Benes Schedules (`n = 4096` and `n = 8192`) -/

private theorem div_1024_preserved (s : Nat) (hs : s ≤ 9) (i : Nat) : (i ^^^ (1 <<< s)) / 1024 = i / 1024 := by
  apply Nat.eq_of_testBit_eq; intro k
  rw [show (1024 : Nat) = 2 ^ 10 from rfl, Nat.testBit_div_two_pow, Nat.testBit_div_two_pow,
    Nat.testBit_xor, Nat.one_shiftLeft, Nat.testBit_two_pow, decide_eq_false (by omega : s ≠ k + 10), Bool.xor_false]
private theorem mod_1024_preserved (s : Nat) (hs : 10 ≤ s) (i : Nat) : (i ^^^ (1 <<< s)) % 1024 = i % 1024 := by
  apply Nat.eq_of_testBit_eq; intro k
  rw [show (1024 : Nat) = 2 ^ 10 from rfl, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow,
    Nat.testBit_xor, Nat.one_shiftLeft, Nat.testBit_two_pow]
  by_cases hk : k < 10
  · rw [decide_eq_true hk, decide_eq_false (by omega : s ≠ k), Bool.xor_false]
  · simp [hk]
private theorem xor_lt_pow2 (w s i : Nat) (hs : s < w) (hi : i < 2 ^ w) : i ^^^ (1 <<< s) < 2 ^ w := by
  rw [Nat.one_shiftLeft]; exact Nat.xor_lt_two_pow hi (Nat.pow_lt_pow_right (by decide) hs)

def pass1Sched (w : Nat) (rev : Bool) : List (Nat × Nat) := (List.range 10).map fun s => (s, layerIdx w rev s)
def center4096Sched (rev : Bool) : List (Nat × Nat) := [(10, layerIdx 12 rev 10), (11, layerIdx 12 rev 11), (10, layerIdx 12 rev 12)]
def center8192Sched (rev : Bool) : List (Nat × Nat) :=
  [(10, layerIdx 13 rev 10), (11, layerIdx 13 rev 11), (12, layerIdx 13 rev 12), (11, layerIdx 13 rev 13), (10, layerIdx 13 rev 14)]
def pass3Sched (w : Nat) (rev : Bool) : List (Nat × Nat) := (List.range 10).map fun j => (9 - j, layerIdx w rev (2 * w - 11 + j))

/-- 3-pass zero-transpose NEON Benes for `n = 4096` (`mceliece348864{,f}`, 23 layers). -/
def neonBenes4096 (r : BitVecState) (bits : BenesBits) (rev : Bool) : BitVecState :=
  let r1 := applyFusedBlocks (· / 1024) (List.range 4) (pass1Sched 12 rev) bits r
  let r2 := applyFusedBlocks (· % 1024) (List.range 1024) (center4096Sched rev) bits r1
  applyFusedBlocks (· / 1024) (List.range 4) (pass3Sched 12 rev) bits r2

/-- 3-pass zero-transpose NEON Benes for `n = 8192` (`mceliece6688128{,f}`, 25 layers). -/
def neonBenes8192 (r : BitVecState) (bits : BenesBits) (rev : Bool) : BitVecState :=
  let r1 := applyFusedBlocks (· / 1024) (List.range 8) (pass1Sched 13 rev) bits r
  let r2 := applyFusedBlocks (· % 1024) (List.range 1024) (center8192Sched rev) bits r1
  applyFusedBlocks (· / 1024) (List.range 8) (pass3Sched 13 rev) bits r2

private theorem threePass_eq_djb (w chunks : Nat) (center : List (Nat × Nat))
    (hw : 10 ≤ w) (hN : 2 ^ w = 1024 * chunks)
    (hsplit : djbSchedule w rev = pass1Sched w rev ++ center ++ pass3Sched w rev)
    (hcenter : ∀ p ∈ center, 10 ≤ p.1 ∧ p.1 < w) (r : BitVecState) (bits : BenesBits) :
    ∀ i, i < 2 ^ w →
      applyFusedBlocks (· / 1024) (List.range chunks) (pass3Sched w rev) bits
        (applyFusedBlocks (· % 1024) (List.range 1024) center bits
          (applyFusedBlocks (· / 1024) (List.range chunks) (pass1Sched w rev) bits r)) i =
      djbApplyBenes w r bits rev i := by
  have hp1 : ∀ p ∈ pass1Sched w rev, p.1 ≤ 9 := by
    intro p hp; simp only [pass1Sched, List.mem_map, List.mem_range] at hp; rcases hp with ⟨s, hs, rfl⟩; omega
  have hp3 : ∀ p ∈ pass3Sched w rev, p.1 ≤ 9 := by
    intro p hp; simp only [pass3Sched, List.mem_map, List.mem_range] at hp; rcases hp with ⟨j, hj, rfl⟩; omega
  have h1 := applyFusedBlocks_eq_on_domain (· / 1024) (List.range chunks) (2 ^ w) (pass1Sched w rev)
    (fun p hp => div_1024_preserved p.1 (hp1 p hp)) (fun x hx => List.mem_range.mpr (by omega))
    List.nodup_range (fun p hp x hx => xor_lt_pow2 w p.1 x (by have := hp1 p hp; omega) hx) bits r r (fun _ _ => rfl)
  have h2 := applyFusedBlocks_eq_on_domain (· % 1024) (List.range 1024) (2 ^ w) center
    (fun p hp => mod_1024_preserved p.1 (hcenter p hp).1) (fun x _ => List.mem_range.mpr (Nat.mod_lt x (by decide)))
    List.nodup_range (fun p hp x hx => xor_lt_pow2 w p.1 x (hcenter p hp).2 hx) bits _ _ h1
  intro i hi; simp only [djbApplyBenes, hsplit, applySchedule_append]
  exact applyFusedBlocks_eq_on_domain (· / 1024) (List.range chunks) (2 ^ w) (pass3Sched w rev)
    (fun p hp => div_1024_preserved p.1 (hp3 p hp)) (fun x hx => List.mem_range.mpr (by omega))
    List.nodup_range (fun p hp x hx => xor_lt_pow2 w p.1 x (by have := hp3 p hp; omega) hx) bits _ _ h2 i hi

/-- Main Theorem 1: 3-pass zero-transpose NEON Benes (`n = 4096`) is bit-exact with 23-layer DJB `apply_benes`. -/
theorem neonBenes4096_eq_djbApplyBenes (r : BitVecState) (bits : BenesBits) (rev : Bool)
    (i : Nat) (hi : i < 4096) : neonBenes4096 r bits rev i = djbApplyBenes 12 r bits rev i :=
  threePass_eq_djb 12 4 (center4096Sched rev) (by omega) (by decide) (by cases rev <;> decide)
    (fun p hp => by simp only [center4096Sched, List.mem_cons, List.not_mem_nil, or_false] at hp; rcases hp with rfl | rfl | rfl <;> omega) r bits i hi
/-- Main Theorem 2: 3-pass zero-transpose NEON Benes (`n = 8192`) is bit-exact with 25-layer DJB `apply_benes`. -/
theorem neonBenes8192_eq_djbApplyBenes (r : BitVecState) (bits : BenesBits) (rev : Bool)
    (i : Nat) (hi : i < 8192) : neonBenes8192 r bits rev i = djbApplyBenes 13 r bits rev i :=
  threePass_eq_djb 13 8 (center8192Sched rev) (by omega) (by decide) (by cases rev <;> decide)
    (fun p hp => by simp only [center8192Sched, List.mem_cons, List.not_mem_nil, or_false] at hp; rcases hp with rfl | rfl | rfl | rfl | rfl <;> omega) r bits i hi
private theorem benes_inverse_of_eq (w : Nat) (f : BitVecState → BenesBits → Bool → BitVecState)
    (heq : ∀ r bits rev i, i < 2 ^ w → f r bits rev i = djbApplyBenes w r bits rev i)
    (hrev : djbSchedule w true = (djbSchedule w false).reverse)
    (r : BitVecState) (bits : BenesBits) (i : Nat) (hi : i < 2 ^ w) : f (f r bits false) bits true i = r i := by
  have hcl : ∀ p ∈ djbSchedule w true, ∀ x, x < 2 ^ w → (x ^^^ (1 <<< p.1)) < 2 ^ w := by
    intro p hp x hx; simp only [djbSchedule, List.mem_map, List.mem_range] at hp
    rcases hp with ⟨idx, hidx, rfl⟩
    exact xor_lt_pow2 w (stageOfLayer w idx) x (by simp only [stageOfLayer]; split <;> omega) hx
  rw [heq _ bits true i hi]
  rw [show djbApplyBenes w (f r bits false) bits true i = djbApplyBenes w (djbApplyBenes w r bits false) bits true i from
    applySchedule_congr (2 ^ w) (djbSchedule w true) hcl bits _ _ (heq r bits false) i hi]
  simp only [djbApplyBenes, hrev]; exact congrFun (applySchedule_reverse_cancel (djbSchedule w false) bits r) i
/-- Main Theorem 3: Forward followed by reverse NEON Benes (`n = 4096`) is the exact identity. -/
theorem neonBenes4096_inverse (r : BitVecState) (bits : BenesBits) (i : Nat) (hi : i < 4096) :
    neonBenes4096 (neonBenes4096 r bits false) bits true i = r i :=
  benes_inverse_of_eq 12 neonBenes4096 neonBenes4096_eq_djbApplyBenes (by decide) r bits i hi
/-- Main Theorem 4: Forward followed by reverse NEON Benes (`n = 8192`) is the exact identity. -/
theorem neonBenes8192_inverse (r : BitVecState) (bits : BenesBits) (i : Nat) (hi : i < 8192) :
    neonBenes8192 (neonBenes8192 r bits false) bits true i = r i :=
  benes_inverse_of_eq 13 neonBenes8192 neonBenes8192_eq_djbApplyBenes (by decide) r bits i hi

end McElieceNeonBenes
