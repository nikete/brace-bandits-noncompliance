import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Rat.Defs
import Mathlib.LinearAlgebra.FiniteDimensional.Basic
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.MeasureTheory.Measure.ProbabilityMeasure
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.NumberTheory.ZetaValues
import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.Probability.Process.HittingTime
import Mathlib.Tactic

open scoped BigOperators

namespace OfCivicFormal

/-!
Formalization scaffold for the main results in
`of_civic_arxiv_with_author_details.tex`.

This module currently contains:
1. a checked proof of the direct-control collapse result in finite-context form;
2. a checked proof of the strict operational-advantage example;
3. finite-dimensional algebra for contextual IV identification;
4. a proved conditional bias factorization identity;
5. deterministic interval-aggregation and separation lemmas underlying the
   finite-context BRACE guarantees.
-/

section StrictOperationalAdvantage

inductive Recommendation where
  | a
  | b
  deriving DecidableEq, Repr

abbrev Treatment := Bool
abbrev HiddenSignal := Bool
abbrev Context := Unit

def reward (x u : Treatment) : Rat :=
  if x = u then 1 else 0

def compliance : Recommendation → HiddenSignal → Treatment
  | .a, u => u
  | .b, _ => false

def recPolicyA : Context → Recommendation := fun _ => .a

def recValue (pi : Context → Recommendation) : Rat :=
  (reward (compliance (pi ()) false) false + reward (compliance (pi ()) true) true) / 2

def strValue (pi : Context → Treatment) : Rat :=
  (reward (pi ()) false + reward (pi ()) true) / 2

theorem recValue_recPolicyA : recValue recPolicyA = 1 := by
  norm_num [recValue, recPolicyA, reward, compliance]

theorem strValue_any (pi : Context → Treatment) : strValue pi = (1 : Rat) / 2 := by
  cases h : pi ()
  · norm_num [strValue, reward, h]
  · norm_num [strValue, reward, h]

theorem strictOperationalAdvantage (pi : Context → Treatment) :
    strValue pi < recValue recPolicyA := by
  rw [strValue_any pi, recValue_recPolicyA]
  norm_num

end StrictOperationalAdvantage

section LinearAlgebraicCore

abbrev Vec (n : Nat) := Fin n → Rat
abbrev Matrix (m n : Nat) := Fin m → Fin n → Rat

def dot {n : Nat} (u v : Vec n) : Rat :=
  ∑ i : Fin n, u i * v i

def matVec {m n : Nat} (A : Matrix m n) (v : Vec n) : Vec m :=
  fun i => ∑ j : Fin n, A i j * v j

def vecSub {n : Nat} (u v : Vec n) : Vec n :=
  fun i => u i - v i

def vecAdd {n : Nat} (u v : Vec n) : Vec n :=
  fun i => u i + v i

def vecNeg {n : Nat} (u : Vec n) : Vec n :=
  fun i => -u i

def matSub {m n : Nat} (A B : Matrix m n) : Matrix m n :=
  fun i j => A i j - B i j

def weightedValue {s k : Nat} (nu : Vec s) (payoff : Fin s → Vec k) (pi : Fin s → Fin k) : Rat :=
  ∑ w : Fin s, nu w * payoff w (pi w)

def recPolicyValue {s k : Nat} (nu : Vec s) (g : Fin s → Vec k) (pi : Fin s → Fin k) : Rat :=
  weightedValue nu g pi

def strPolicyValue {s k : Nat} (nu : Vec s) (mu : Fin s → Vec k) (pi : Fin s → Fin k) : Rat :=
  weightedValue nu mu pi

/--
Finite-context version of the direct-control collapse proposition. In this
representation, direct control is exactly the case where the operational and
structural payoff tables agree.
-/
theorem recTrtCollapseOfEqualPayoff
    {s k : Nat}
    (nu : Vec s)
    (g mu : Fin s → Vec k)
    (pi : Fin s → Fin k)
    (hEqual : g = mu) :
    recPolicyValue nu g pi = strPolicyValue nu mu pi := by
  simp [hEqual, recPolicyValue, strPolicyValue]

def IsLeftInverse {n : Nat} (pinv p : Matrix n n) : Prop :=
  ∀ v, matVec pinv (matVec p v) = v

def vecSupNorm {n : Nat} [NeZero n] (u : Vec n) : Rat :=
  ((Finset.univ.image fun i : Fin n => |u i|).max' (Finset.univ_nonempty.image _))

def matRowAbsSum {n : Nat} (A : Matrix n n) (i : Fin n) : Rat :=
  ∑ j : Fin n, |A i j|

def matInfNorm {n : Nat} [NeZero n] (A : Matrix n n) : Rat :=
  ((Finset.univ.image fun i : Fin n => matRowAbsSum A i).max' (Finset.univ_nonempty.image _))

def MatInfBound {n : Nat} [NeZero n] (A : Matrix n n) (c : Rat) : Prop :=
  ∀ v, vecSupNorm (matVec A v) ≤ c * vecSupNorm v

def Certified {n : Nat} [NeZero n] (p hatP hatPInv : Matrix n n) : Prop :=
  matInfNorm hatPInv * matInfNorm (matSub p hatP) ≤ (1 : Rat) / 2

theorem matVec_sub {m n : Nat} (A : Matrix m n) (u v : Vec n) :
    matVec A (vecSub u v) = vecSub (matVec A u) (matVec A v) := by
  funext i
  simp [matVec, vecSub, mul_sub, Finset.sum_sub_distrib]

theorem matVec_add {m n : Nat} (A : Matrix m n) (u v : Vec n) :
    matVec A (vecAdd u v) = vecAdd (matVec A u) (matVec A v) := by
  funext i
  simp [matVec, vecAdd, mul_add, Finset.sum_add_distrib]

theorem matVec_neg {m n : Nat} (A : Matrix m n) (u : Vec n) :
    matVec A (vecNeg u) = vecNeg (matVec A u) := by
  funext i
  simp [matVec, vecNeg, mul_neg, Finset.sum_neg_distrib]

theorem matSub_mulVec {m n : Nat} (A B : Matrix m n) (v : Vec n) :
    matVec (matSub A B) v = vecSub (matVec A v) (matVec B v) := by
  funext i
  simp [matVec, matSub, vecSub, sub_mul, Finset.sum_sub_distrib]

theorem vecSub_eq_vecNeg {n : Nat} (u v : Vec n) :
    vecSub u v = vecNeg (vecSub v u) := by
  funext i
  simp [vecSub, vecNeg]

theorem abs_le_vecSupNorm {n : Nat} [NeZero n] (u : Vec n) (i : Fin n) :
    |u i| ≤ vecSupNorm u := by
  classical
  unfold vecSupNorm
  exact Finset.le_max'
    ((Finset.univ.image fun j : Fin n => |u j|))
    (|u i|)
    (Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩)

theorem vecSupNorm_nonneg {n : Nat} [NeZero n] (u : Vec n) : 0 ≤ vecSupNorm u := by
  exact le_trans (abs_nonneg (u 0)) (abs_le_vecSupNorm u 0)

@[simp] theorem vecSupNorm_zero {n : Nat} [NeZero n] : vecSupNorm (0 : Vec n) = 0 := by
  classical
  unfold vecSupNorm
  have hs : (Finset.univ.image fun _i : Fin n => (0 : Rat)) = ({0} : Finset Rat) := by
    ext x
    simp [eq_comm]
  symm
  simp [hs]

theorem vecSupNorm_le_iff {n : Nat} [NeZero n] {u : Vec n} {c : Rat} :
    vecSupNorm u ≤ c ↔ ∀ i, |u i| ≤ c := by
  constructor
  · intro h i
    exact (abs_le_vecSupNorm u i).trans h
  · intro h
    classical
    let s : Finset Rat := Finset.univ.image fun i : Fin n => |u i|
    have hs : s.Nonempty := Finset.univ_nonempty.image _
    change s.max' hs ≤ c
    exact Finset.max'_le (s := s) (H := hs) c (by
      intro x hx
      rcases Finset.mem_image.mp hx with ⟨i, -, rfl⟩
      exact h i)

theorem eq_zero_of_vecSupNorm_eq_zero {n : Nat} [NeZero n] {u : Vec n}
    (h : vecSupNorm u = 0) : u = 0 := by
  funext i
  have hi : |u i| ≤ 0 := by simpa [h] using abs_le_vecSupNorm u i
  exact abs_eq_zero.mp (le_antisymm hi (abs_nonneg _))

theorem vecSupNorm_add_le {n : Nat} [NeZero n] (u v : Vec n) :
    vecSupNorm (vecAdd u v) ≤ vecSupNorm u + vecSupNorm v := by
  refine (vecSupNorm_le_iff).2 ?_
  intro i
  calc
    |vecAdd u v i| = |u i + v i| := by simp [vecAdd]
    _ ≤ |u i| + |v i| := abs_add_le _ _
    _ ≤ vecSupNorm u + vecSupNorm v := add_le_add (abs_le_vecSupNorm u i) (abs_le_vecSupNorm v i)

theorem vecSupNorm_sub_right_le {n : Nat} [NeZero n] (u v : Vec n) :
    vecSupNorm v ≤ vecSupNorm u + vecSupNorm (vecSub u v) := by
  refine (vecSupNorm_le_iff).2 ?_
  intro i
  calc
    |v i| = |u i - (u i - v i)| := by ring_nf
    _ ≤ |u i| + |u i - v i| := abs_sub _ _
    _ ≤ vecSupNorm u + vecSupNorm (vecSub u v) := by
      exact add_le_add (abs_le_vecSupNorm u i) (abs_le_vecSupNorm (vecSub u v) i)

theorem matRowAbsSum_nonneg {n : Nat} (A : Matrix n n) (i : Fin n) : 0 ≤ matRowAbsSum A i := by
  exact Finset.sum_nonneg (fun _ _ => abs_nonneg _)

theorem matRowAbsSum_le_matInfNorm {n : Nat} [NeZero n] (A : Matrix n n) (i : Fin n) :
    matRowAbsSum A i ≤ matInfNorm A := by
  classical
  unfold matInfNorm
  exact Finset.le_max'
    ((Finset.univ.image fun j : Fin n => matRowAbsSum A j))
    (matRowAbsSum A i)
    (Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩)

theorem matInfNorm_nonneg {n : Nat} [NeZero n] (A : Matrix n n) : 0 ≤ matInfNorm A := by
  exact le_trans (matRowAbsSum_nonneg A 0) (matRowAbsSum_le_matInfNorm A 0)

theorem abs_matVec_le_matRowAbsSum_mul_vecSupNorm
    {n : Nat} [NeZero n] (A : Matrix n n) (u : Vec n) (i : Fin n) :
    |matVec A u i| ≤ matRowAbsSum A i * vecSupNorm u := by
  calc
    |matVec A u i| = |∑ j : Fin n, A i j * u j| := by simp [matVec]
    _ ≤ ∑ j : Fin n, |A i j * u j| := by
      exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j : Fin n, |A i j| * vecSupNorm u := by
      refine Finset.sum_le_sum ?_
      intro j _
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (abs_le_vecSupNorm u j) (abs_nonneg _)
    _ = matRowAbsSum A i * vecSupNorm u := by
      simp [matRowAbsSum, Finset.sum_mul]

theorem vecSupNorm_matVec_le {n : Nat} [NeZero n] (A : Matrix n n) (u : Vec n) :
    vecSupNorm (matVec A u) ≤ matInfNorm A * vecSupNorm u := by
  refine (vecSupNorm_le_iff).2 ?_
  intro i
  calc
    |matVec A u i| ≤ matRowAbsSum A i * vecSupNorm u :=
      abs_matVec_le_matRowAbsSum_mul_vecSupNorm A u i
    _ ≤ matInfNorm A * vecSupNorm u := by
      exact mul_le_mul_of_nonneg_right (matRowAbsSum_le_matInfNorm A i) (vecSupNorm_nonneg u)

theorem vecSub_eq_vecAdd_sub_chain {n : Nat} (a b c : Vec n) :
    vecSub a b = vecAdd (vecSub a c) (vecSub c b) := by
  funext i
  simp [vecSub, vecAdd]

theorem plugInErrorDecomposition
    {k : Nat}
    (p hatP hatPInv : Matrix k k)
    (g mu hatG hatMu : Vec k)
    (hHatMu : hatMu = matVec hatPInv hatG)
    (hModel : g = matVec p mu)
    (hLeftInv : IsLeftInverse hatPInv hatP) :
    vecSub hatMu mu =
      matVec hatPInv (vecAdd (vecSub hatG g) (matVec (matSub p hatP) mu)) := by
  rw [hHatMu, hModel]
  have hInv : mu = matVec hatPInv (matVec hatP mu) := by
    simpa using Eq.symm (hLeftInv mu)
  conv_lhs => rw [hInv]
  rw [matSub_mulVec, matVec_add, matVec_sub, matVec_sub]
  simpa using vecSub_eq_vecAdd_sub_chain
    (matVec hatPInv hatG)
    (matVec hatPInv (matVec hatP mu))
    (matVec hatPInv (matVec p mu))

theorem plugInInversionBound
    {k : Nat} [NeZero k]
    (p hatP hatPInv : Matrix k k)
    (g mu hatG hatMu : Vec k)
    {a b : Rat}
    (hHatMu : hatMu = matVec hatPInv hatG)
    (hModel : g = matVec p mu)
    (hLeftInv : IsLeftInverse hatPInv hatP)
    (hMuBound : vecSupNorm mu ≤ 1)
    (hPError : matInfNorm (matSub p hatP) ≤ a)
    (hGError : vecSupNorm (vecSub hatG g) ≤ b)
    (ha : 0 ≤ a) :
    vecSupNorm (vecSub hatMu mu) ≤ matInfNorm hatPInv * (a + b) := by
  rw [plugInErrorDecomposition p hatP hatPInv g mu hatG hatMu hHatMu hModel hLeftInv]
  calc
    vecSupNorm (matVec hatPInv (vecAdd (vecSub hatG g) (matVec (matSub p hatP) mu))) ≤
        matInfNorm hatPInv *
          vecSupNorm (vecAdd (vecSub hatG g) (matVec (matSub p hatP) mu)) :=
      vecSupNorm_matVec_le hatPInv _
    _ ≤ matInfNorm hatPInv *
          (vecSupNorm (vecSub hatG g) + vecSupNorm (matVec (matSub p hatP) mu)) := by
      exact mul_le_mul_of_nonneg_left
        (vecSupNorm_add_le _ _)
        (matInfNorm_nonneg _)
    _ ≤ matInfNorm hatPInv *
          (b + matInfNorm (matSub p hatP) * vecSupNorm mu) := by
      exact mul_le_mul_of_nonneg_left
        (add_le_add hGError (vecSupNorm_matVec_le (matSub p hatP) mu))
        (matInfNorm_nonneg _)
    _ ≤ matInfNorm hatPInv * (b + a * 1) := by
      exact mul_le_mul_of_nonneg_left
        (add_le_add le_rfl (mul_le_mul hPError hMuBound (vecSupNorm_nonneg _) ha))
        (matInfNorm_nonneg _)
    _ = matInfNorm hatPInv * (a + b) := by ring

theorem residualBoundOfCertified
    {k : Nat} [NeZero k]
    (p hatP hatPInv : Matrix k k)
    (hLeftInv : IsLeftInverse hatPInv hatP)
    (u : Vec k) :
    vecSupNorm (vecSub (matVec hatPInv (matVec p u)) u) ≤
      (matInfNorm hatPInv * matInfNorm (matSub p hatP)) * vecSupNorm u := by
  have hEq :
      vecSub (matVec hatPInv (matVec p u)) u =
        matVec hatPInv (matVec (matSub p hatP) u) := by
    funext i
    simp [matSub_mulVec, matVec_sub, vecSub, hLeftInv u]
  rw [hEq]
  calc
    vecSupNorm (matVec hatPInv (matVec (matSub p hatP) u)) ≤
        matInfNorm hatPInv * vecSupNorm (matVec (matSub p hatP) u) :=
      vecSupNorm_matVec_le hatPInv _
    _ ≤ matInfNorm hatPInv * (matInfNorm (matSub p hatP) * vecSupNorm u) := by
      exact mul_le_mul_of_nonneg_left
        (vecSupNorm_matVec_le (matSub p hatP) u)
        (matInfNorm_nonneg _)
    _ = (matInfNorm hatPInv * matInfNorm (matSub p hatP)) * vecSupNorm u := by ring

theorem preimageBoundOfCertified
    {k : Nat} [NeZero k]
    (p hatP hatPInv : Matrix k k)
    (hLeftInv : IsLeftInverse hatPInv hatP)
    (hCert : Certified p hatP hatPInv)
    (u : Vec k) :
    vecSupNorm u ≤ 2 * matInfNorm hatPInv * vecSupNorm (matVec p u) := by
  have hResidual :
      vecSupNorm (vecSub (matVec hatPInv (matVec p u)) u) ≤ ((1 : Rat) / 2) * vecSupNorm u := by
    calc
      vecSupNorm (vecSub (matVec hatPInv (matVec p u)) u) ≤
          (matInfNorm hatPInv * matInfNorm (matSub p hatP)) * vecSupNorm u :=
        residualBoundOfCertified p hatP hatPInv hLeftInv u
      _ ≤ ((1 : Rat) / 2) * vecSupNorm u := by
        exact mul_le_mul_of_nonneg_right hCert (vecSupNorm_nonneg _)
  have hApprox :
      vecSupNorm u ≤
        vecSupNorm (matVec hatPInv (matVec p u)) +
          vecSupNorm (vecSub (matVec hatPInv (matVec p u)) u) :=
    vecSupNorm_sub_right_le _ _
  have hPush :
      vecSupNorm (matVec hatPInv (matVec p u)) ≤
        matInfNorm hatPInv * vecSupNorm (matVec p u) :=
    vecSupNorm_matVec_le hatPInv _
  have hNonneg : 0 ≤ vecSupNorm u := vecSupNorm_nonneg u
  linarith

theorem eq_zero_of_certified_matVec_eq_zero
    {k : Nat} [NeZero k]
    (p hatP hatPInv : Matrix k k)
    (hLeftInv : IsLeftInverse hatPInv hatP)
    (hCert : Certified p hatP hatPInv)
    {u : Vec k}
    (hZero : matVec p u = 0) :
    u = 0 := by
  have hBound := preimageBoundOfCertified p hatP hatPInv hLeftInv hCert u
  have hNormZero : vecSupNorm u = 0 := by
    have : vecSupNorm u ≤ 0 := by
      simpa [hZero] using hBound
    exact le_antisymm this (vecSupNorm_nonneg u)
  exact eq_zero_of_vecSupNorm_eq_zero hNormZero

theorem injective_toLin'_of_certified
    {k : Nat} [NeZero k]
    (p hatP hatPInv : Matrix k k)
    (hLeftInv : IsLeftInverse hatPInv hatP)
    (hCert : Certified p hatP hatPInv) :
    Function.Injective (Matrix.toLin' p) := by
  intro u v hEq
  have hEq' : matVec p u = matVec p v := by
    simpa [matVec] using hEq
  have hZero : matVec p (vecSub u v) = 0 := by
    rw [matVec_sub, hEq']
    funext i
    simp [vecSub]
  have hVecZero :=
    eq_zero_of_certified_matVec_eq_zero p hatP hatPInv hLeftInv hCert hZero
  funext i
  have hi := congrFun hVecZero i
  simp [vecSub] at hi
  linarith

noncomputable def certifiedLeftInverse
    {k : Nat} [NeZero k]
    (p hatP hatPInv : Matrix k k)
    (hLeftInv : IsLeftInverse hatPInv hatP)
    (hCert : Certified p hatP hatPInv) : Matrix k k :=
  LinearMap.toMatrix'
    (((LinearEquiv.ofInjectiveEndo
        (Matrix.toLin' p)
        (injective_toLin'_of_certified p hatP hatPInv hLeftInv hCert))
      ).symm : (Fin k → Rat) ≃ₗ[Rat] (Fin k → Rat)).toLinearMap

theorem certifiedLeftInverse_spec
    {k : Nat} [NeZero k]
    (p hatP hatPInv : Matrix k k)
    (hLeftInv : IsLeftInverse hatPInv hatP)
    (hCert : Certified p hatP hatPInv) :
    IsLeftInverse (certifiedLeftInverse p hatP hatPInv hLeftInv hCert) p := by
  intro u
  let e :
      (Fin k → Rat) ≃ₗ[Rat] (Fin k → Rat) :=
    LinearEquiv.ofInjectiveEndo
      (Matrix.toLin' p)
      (injective_toLin'_of_certified p hatP hatPInv hLeftInv hCert)
  have h : (e.symm : (Fin k → Rat) →ₗ[Rat] (Fin k → Rat)) (e u) = u :=
    e.symm_apply_apply u
  change
    (Matrix.toLin' (certifiedLeftInverse p hatP hatPInv hLeftInv hCert))
      ((Matrix.toLin' p) u) = u
  simpa [e, certifiedLeftInverse, matVec] using h

theorem certifiedLeftInverse_bound
    {k : Nat} [NeZero k]
    (p hatP hatPInv : Matrix k k)
    (hLeftInv : IsLeftInverse hatPInv hatP)
    (hCert : Certified p hatP hatPInv) :
    MatInfBound (certifiedLeftInverse p hatP hatPInv hLeftInv hCert) (2 * matInfNorm hatPInv) := by
  intro u
  have hRightInv :
      matVec p (matVec (certifiedLeftInverse p hatP hatPInv hLeftInv hCert) u) = u := by
    let e :
        (Fin k → Rat) ≃ₗ[Rat] (Fin k → Rat) :=
      LinearEquiv.ofInjectiveEndo
        (Matrix.toLin' p)
        (injective_toLin'_of_certified p hatP hatPInv hLeftInv hCert)
    suffices
        (Matrix.toLin' p) (((e.symm : (Fin k → Rat) →ₗ[Rat] (Fin k → Rat)) u)) = u by
      have hInvApply :
          matVec (certifiedLeftInverse p hatP hatPInv hLeftInv hCert) u =
            ((e.symm : (Fin k → Rat) →ₗ[Rat] (Fin k → Rat)) u) := by
        change
          (Matrix.toLin' (LinearMap.toMatrix' ((e.symm : (Fin k → Rat) →ₗ[Rat] (Fin k → Rat))))) u =
            ((e.symm : (Fin k → Rat) →ₗ[Rat] (Fin k → Rat)) u)
        exact LinearMap.congr_fun
          (Matrix.toLin'_toMatrix' ((e.symm : (Fin k → Rat) →ₗ[Rat] (Fin k → Rat))))
          u
      simpa [hInvApply, matVec] using this
    exact e.apply_symm_apply u
  have hPre :=
    preimageBoundOfCertified p hatP hatPInv hLeftInv hCert
      (matVec (certifiedLeftInverse p hatP hatPInv hLeftInv hCert) u)
  simpa [hRightInv, mul_assoc] using hPre

theorem plugInInversionAndCertification
    {k : Nat} [NeZero k]
    (p hatP hatPInv : Matrix k k)
    (g mu hatG hatMu : Vec k)
    {a b : Rat}
    (hHatMu : hatMu = matVec hatPInv hatG)
    (hModel : g = matVec p mu)
    (hLeftInv : IsLeftInverse hatPInv hatP)
    (hMuBound : vecSupNorm mu ≤ 1)
    (hPError : matInfNorm (matSub p hatP) ≤ a)
    (hGError : vecSupNorm (vecSub hatG g) ≤ b)
    (ha : 0 ≤ a)
    (hCert : Certified p hatP hatPInv) :
    vecSupNorm (vecSub hatMu mu) ≤ matInfNorm hatPInv * (a + b) ∧
      ∃ pInv : Matrix k k, IsLeftInverse pInv p ∧ MatInfBound pInv (2 * matInfNorm hatPInv) := by
  refine ⟨?_, ?_⟩
  · exact plugInInversionBound p hatP hatPInv g mu hatG hatMu
      hHatMu hModel hLeftInv hMuBound hPError hGError ha
  · refine ⟨certifiedLeftInverse p hatP hatPInv hLeftInv hCert, ?_, ?_⟩
    · exact certifiedLeftInverse_spec p hatP hatPInv hLeftInv hCert
    · exact certifiedLeftInverse_bound p hatP hatPInv hLeftInv hCert

theorem contextualIVIdentification
    {k : Nat}
    (p pinv : Matrix k k)
    (g mu : Vec k)
    (hModel : g = matVec p mu)
    (hLeftInv : IsLeftInverse pinv p) :
    mu = matVec pinv g := by
  rw [hModel]
  simpa using Eq.symm (hLeftInv mu)

/--
Algebraic core of the rich-context conditional bias factorization.  This is the
finite-dimensional identity behind the rich-context conditional bias
factorization lemma in the paper.
-/
theorem conditionalBiasFactorization
    {k : Nat}
    (p0 hatP hatPInv : Matrix k k)
    (mu0 hatMu g0 : Vec k)
    (act : Fin k)
    (hModel : g0 = matVec p0 mu0)
    (hLeftInv : IsLeftInverse hatPInv hatP) :
    hatMu act + matVec hatPInv (vecSub g0 (matVec p0 hatMu)) act - mu0 act =
      matVec hatPInv (matVec (matSub hatP p0) (vecSub hatMu mu0)) act := by
  rw [hModel, matSub_mulVec, matVec_sub, matVec_sub]
  have hInv : matVec hatPInv (matVec hatP (vecSub hatMu mu0)) act = vecSub hatMu mu0 act := by
    exact congrFun (hLeftInv (vecSub hatMu mu0)) act
  have hInner :
      vecSub (matVec p0 mu0) (matVec p0 hatMu) =
        vecNeg (matVec p0 (vecSub hatMu mu0)) := by
    rw [← matVec_sub, vecSub_eq_vecNeg, matVec_neg]
  have hOuter :
      vecSub (matVec hatPInv (matVec p0 mu0)) (matVec hatPInv (matVec p0 hatMu)) =
        vecNeg (matVec hatPInv (matVec p0 (vecSub hatMu mu0))) := by
    rw [← matVec_sub, hInner, matVec_neg]
  rw [hOuter]
  simp [vecSub, vecNeg, hInv]
  ring

end LinearAlgebraicCore

section ObjectiveSpecificStatements

abbrev Policy (s k : Nat) := Fin s → Fin k

def IntervalsCover {α : Type} (value : α → Rat) (lcb ucb : Nat → α → Rat) : Prop :=
  ∀ r a, lcb r a ≤ value a ∧ value a ≤ ucb r a

def SeparatesAt {α : Type} (lcb ucb : α → Rat) (best : α) : Prop :=
  ∀ a, a ≠ best → ucb a < lcb best

structure FiniteContextInstance (s k : Nat) where
  nu : Vec s
  g : Fin s → Vec k
  mu : Fin s → Vec k
  p : Fin s → Matrix k k

def contextError {s : Nat} (d : Vec s) : Rat :=
  ∑ w : Fin s, d w

def policyLowerBound {s k : Nat}
    (hatNu : Vec s) (lower : Fin s → Vec k) (d : Vec s) (pi : Policy s k) : Rat :=
  (∑ w : Fin s, hatNu w * lower w (pi w)) - contextError d

def policyUpperBound {s k : Nat}
    (hatNu : Vec s) (upper : Fin s → Vec k) (d : Vec s) (pi : Policy s k) : Rat :=
  (∑ w : Fin s, hatNu w * upper w (pi w)) + contextError d

def selectedPayoff {s k : Nat} (payoff : Fin s → Vec k) (pi : Policy s k) : Vec s :=
  fun w => payoff w (pi w)

set_option maxHeartbeats 400000 in
-- Finite-sum normalization for the aggregated interval width is unusually expensive here.
theorem policyIntervalWidth
    {s k : Nat}
    (hatNu d : Vec s)
    (lower upper : Fin s → Vec k)
    (pi : Policy s k) :
    policyUpperBound hatNu upper d pi - policyLowerBound hatNu lower d pi =
      (∑ w : Fin s, hatNu w * (upper w (pi w) - lower w (pi w))) +
        2 * contextError d := by
  let A : Rat := ∑ w : Fin s, hatNu w * upper w (pi w)
  let B : Rat := ∑ w : Fin s, hatNu w * lower w (pi w)
  let C : Rat := contextError d
  have hABC : (A + C) - (B - C) = (A - B) + 2 * C := by ring
  unfold policyUpperBound policyLowerBound
  change (A + C) - (B - C) =
    (∑ w : Fin s, hatNu w * (upper w (pi w) - lower w (pi w))) +
      2 * contextError d
  calc
    (A + C) - (B - C) = (A - B) + 2 * C := hABC
    _ = (∑ w : Fin s, (hatNu w * upper w (pi w) - hatNu w * lower w (pi w))) +
          2 * contextError d := by
      dsimp [A, B, C]
      rw [Finset.sum_sub_distrib]
    _ = (∑ w : Fin s, hatNu w * (upper w (pi w) - lower w (pi w))) +
          2 * contextError d := by
      refine congrArg (fun t => t + 2 * contextError d) ?_
      refine Finset.sum_congr rfl ?_
      intro w _
      rw [mul_sub]

set_option maxHeartbeats 400000 in
-- This proof immediately rewrites through `policyIntervalWidth`, so it hits the same arithmetic blow-up.
theorem policyIntervalWidth_le_of_localWidth
    {s k : Nat}
    (hatNu d : Vec s)
    (lower upper : Fin s → Vec k)
    (pi : Policy s k)
    {c : Rat}
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu w)
    (hLocalWidth : ∀ w x, upper w x - lower w x ≤ c) :
    policyUpperBound hatNu upper d pi - policyLowerBound hatNu lower d pi ≤
      c * (∑ w : Fin s, hatNu w) + 2 * contextError d := by
  let A : Rat := ∑ w : Fin s, hatNu w * upper w (pi w)
  let B : Rat := ∑ w : Fin s, hatNu w * lower w (pi w)
  let C : Rat := contextError d
  have hABC : (A + C) - (B - C) = (A - B) + 2 * C := by ring
  have hSum :
      A - B ≤ c * (∑ w : Fin s, hatNu w) := by
    dsimp [A, B]
    calc
      (∑ w : Fin s, hatNu w * upper w (pi w)) -
          (∑ w : Fin s, hatNu w * lower w (pi w))
        = ∑ w : Fin s, (hatNu w * upper w (pi w) - hatNu w * lower w (pi w)) := by
            rw [Finset.sum_sub_distrib]
      _ ≤ ∑ w : Fin s, hatNu w * c := by
        refine Finset.sum_le_sum ?_
        intro w _
        simpa [mul_sub] using
          (mul_le_mul_of_nonneg_left (hLocalWidth w (pi w)) (hHatNuNonneg w))
      _ = c * (∑ w : Fin s, hatNu w) := by
        calc
          ∑ w : Fin s, hatNu w * c = (∑ w : Fin s, hatNu w) * c := by
            simp [Finset.sum_mul]
          _ = c * (∑ w : Fin s, hatNu w) := by ring
  unfold policyUpperBound policyLowerBound
  calc
    (A + C) - (B - C) = (A - B) + 2 * C := hABC
    _ ≤ c * (∑ w : Fin s, hatNu w) + 2 * C := by
      exact add_le_add hSum le_rfl
    _ = c * (∑ w : Fin s, hatNu w) + 2 * contextError d := by rfl

theorem policyIntervalWidth_le_of_normalizedWeights
    {s k : Nat}
    (hatNu d : Vec s)
    (lower upper : Fin s → Vec k)
    (pi : Policy s k)
    {c : Rat}
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu w)
    (hMass : ∑ w : Fin s, hatNu w = 1)
    (hLocalWidth : ∀ w x, upper w x - lower w x ≤ c) :
    policyUpperBound hatNu upper d pi - policyLowerBound hatNu lower d pi ≤
      c + 2 * contextError d := by
  calc
    policyUpperBound hatNu upper d pi - policyLowerBound hatNu lower d pi
      ≤ c * (∑ w : Fin s, hatNu w) + 2 * contextError d :=
        policyIntervalWidth_le_of_localWidth hatNu d lower upper pi hHatNuNonneg hLocalWidth
    _ = c + 2 * contextError d := by
      rw [hMass]
      ring

theorem empiricalTerm_le_trueTerm_add_error
    {s : Nat}
    (nu hatNu d q : Vec s)
    (hClose : ∀ w, |nu w - hatNu w| ≤ d w)
    (hUnit : ∀ w, 0 ≤ q w ∧ q w ≤ 1) :
    ∀ w, hatNu w * q w ≤ nu w * q w + d w := by
  intro w
  have hAbs := hClose w
  have hBounds := abs_le.mp hAbs
  have hq0 := (hUnit w).1
  have hq1 := (hUnit w).2
  have hd : 0 ≤ d w := by
    have hAbsNonneg : 0 ≤ |nu w - hatNu w| := abs_nonneg (nu w - hatNu w)
    linarith
  have hDelta : hatNu w - nu w ≤ d w := by
    linarith
  nlinarith

theorem trueTerm_le_empiricalTerm_add_error
    {s : Nat}
    (nu hatNu d q : Vec s)
    (hClose : ∀ w, |nu w - hatNu w| ≤ d w)
    (hUnit : ∀ w, 0 ≤ q w ∧ q w ≤ 1) :
    ∀ w, nu w * q w ≤ hatNu w * q w + d w := by
  intro w
  have hAbs := hClose w
  have hBounds := abs_le.mp hAbs
  have hq0 := (hUnit w).1
  have hq1 := (hUnit w).2
  have hd : 0 ≤ d w := by
    have hAbsNonneg : 0 ≤ |nu w - hatNu w| := abs_nonneg (nu w - hatNu w)
    linarith
  have hDelta : nu w - hatNu w ≤ d w := by
    exact hBounds.2
  nlinarith

theorem policyLowerBound_le_weightedValue
    {s k : Nat}
    (nu hatNu d : Vec s)
    (payoff lower : Fin s → Vec k)
    (pi : Policy s k)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu w)
    (hNuClose : ∀ w, |nu w - hatNu w| ≤ d w)
    (hUnit : ∀ w x, 0 ≤ payoff w x ∧ payoff w x ≤ 1)
    (hLower : ∀ w x, lower w x ≤ payoff w x) :
    policyLowerBound hatNu lower d pi ≤ weightedValue nu payoff pi := by
  let q : Vec s := selectedPayoff payoff pi
  have hLowerEmp :
      ∑ w : Fin s, hatNu w * lower w (pi w) ≤ ∑ w : Fin s, hatNu w * q w := by
    refine Finset.sum_le_sum ?_
    intro w _
    have hHat := hHatNuNonneg w
    have hLoc := hLower w (pi w)
    dsimp [q, selectedPayoff]
    nlinarith
  have hEmpTrue :
      ∑ w : Fin s, hatNu w * q w ≤ ∑ w : Fin s, nu w * q w + contextError d := by
    have hTerm :
        ∀ w : Fin s, hatNu w * q w ≤ nu w * q w + d w :=
      empiricalTerm_le_trueTerm_add_error nu hatNu d q hNuClose
        (fun w => by simpa [q, selectedPayoff] using hUnit w (pi w))
    have hSum :
        ∑ w : Fin s, hatNu w * q w ≤ ∑ w : Fin s, (nu w * q w + d w) := by
      exact Finset.sum_le_sum (fun w _ => hTerm w)
    simpa [contextError, Finset.sum_add_distrib] using hSum
  have hAux :
      ∑ w : Fin s, hatNu w * lower w (pi w) ≤
        ∑ w : Fin s, nu w * payoff w (pi w) + contextError d :=
    le_trans hLowerEmp hEmpTrue
  unfold policyLowerBound weightedValue
  linarith

theorem weightedValue_le_policyUpperBound
    {s k : Nat}
    (nu hatNu d : Vec s)
    (payoff upper : Fin s → Vec k)
    (pi : Policy s k)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu w)
    (hNuClose : ∀ w, |nu w - hatNu w| ≤ d w)
    (hUnit : ∀ w x, 0 ≤ payoff w x ∧ payoff w x ≤ 1)
    (hUpper : ∀ w x, payoff w x ≤ upper w x) :
    weightedValue nu payoff pi ≤ policyUpperBound hatNu upper d pi := by
  let q : Vec s := selectedPayoff payoff pi
  have hTrueEmp :
      ∑ w : Fin s, nu w * q w ≤ ∑ w : Fin s, hatNu w * q w + contextError d := by
    have hTerm :
        ∀ w : Fin s, nu w * q w ≤ hatNu w * q w + d w :=
      trueTerm_le_empiricalTerm_add_error nu hatNu d q hNuClose
        (fun w => by simpa [q, selectedPayoff] using hUnit w (pi w))
    have hSum :
        ∑ w : Fin s, nu w * q w ≤ ∑ w : Fin s, (hatNu w * q w + d w) := by
      exact Finset.sum_le_sum (fun w _ => hTerm w)
    simpa [contextError, Finset.sum_add_distrib] using hSum
  have hEmpUpper :
      ∑ w : Fin s, hatNu w * q w ≤ ∑ w : Fin s, hatNu w * upper w (pi w) := by
    refine Finset.sum_le_sum ?_
    intro w _
    have hHat := hHatNuNonneg w
    have hLoc := hUpper w (pi w)
    dsimp [q, selectedPayoff]
    nlinarith
  have hAux :
      ∑ w : Fin s, nu w * payoff w (pi w) ≤
        ∑ w : Fin s, hatNu w * upper w (pi w) + contextError d := by
    dsimp [q, selectedPayoff] at hTrueEmp hEmpUpper
    linarith
  unfold policyUpperBound weightedValue
  linarith

theorem intervalsCoverFromLocal
    {s k : Nat}
    (nu : Vec s)
    (payoff : Fin s → Vec k)
    (hatNu d : Nat → Vec s)
    (lower upper : Nat → Fin s → Vec k)
    (hHatNuNonneg : ∀ r w, 0 ≤ hatNu r w)
    (hNuClose : ∀ r w, |nu w - hatNu r w| ≤ d r w)
    (hUnit : ∀ w x, 0 ≤ payoff w x ∧ payoff w x ≤ 1)
    (hLocal : ∀ r w x, lower r w x ≤ payoff w x ∧ payoff w x ≤ upper r w x) :
    IntervalsCover
      (weightedValue nu payoff)
      (fun r pi => policyLowerBound (hatNu r) (lower r) (d r) pi)
      (fun r pi => policyUpperBound (hatNu r) (upper r) (d r) pi) := by
  intro r pi
  constructor
  · exact policyLowerBound_le_weightedValue
      nu (hatNu r) (d r) payoff (lower r) pi
      (hHatNuNonneg r) (hNuClose r) hUnit (fun w x => (hLocal r w x).1)
  · exact weightedValue_le_policyUpperBound
      nu (hatNu r) (d r) payoff (upper r) pi
      (hHatNuNonneg r) (hNuClose r) hUnit (fun w x => (hLocal r w x).2)

theorem operationalInferenceValidity
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Nat → Vec s)
    (lower upper : Nat → Fin s → Vec k)
    (hHatNuNonneg : ∀ r w, 0 ≤ hatNu r w)
    (hNuClose : ∀ r w, |inst.nu w - hatNu r w| ≤ d r w)
    (hUnit : ∀ w x, 0 ≤ inst.g w x ∧ inst.g w x ≤ 1)
    (hLocal : ∀ r w x, lower r w x ≤ inst.g w x ∧ inst.g w x ≤ upper r w x) :
    IntervalsCover
      (recPolicyValue inst.nu inst.g)
      (fun r pi => policyLowerBound (hatNu r) (lower r) (d r) pi)
      (fun r pi => policyUpperBound (hatNu r) (upper r) (d r) pi) := by
  simpa [recPolicyValue, weightedValue] using
    intervalsCoverFromLocal inst.nu inst.g hatNu d lower upper
      hHatNuNonneg hNuClose hUnit hLocal

theorem inferenceValidity
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Nat → Vec s)
    (lower upper : Nat → Fin s → Vec k)
    (hHatNuNonneg : ∀ r w, 0 ≤ hatNu r w)
    (hNuClose : ∀ r w, |inst.nu w - hatNu r w| ≤ d r w)
    (hUnit : ∀ w x, 0 ≤ inst.mu w x ∧ inst.mu w x ≤ 1)
    (hLocal : ∀ r w x, lower r w x ≤ inst.mu w x ∧ inst.mu w x ≤ upper r w x) :
    IntervalsCover
      (strPolicyValue inst.nu inst.mu)
      (fun r pi => policyLowerBound (hatNu r) (lower r) (d r) pi)
      (fun r pi => policyUpperBound (hatNu r) (upper r) (d r) pi) := by
  simpa [strPolicyValue, weightedValue] using
    intervalsCoverFromLocal inst.nu inst.mu hatNu d lower upper
      hHatNuNonneg hNuClose hUnit hLocal

theorem separationImpliesOptimality
    {α : Type}
    (value lcb ucb : α → Rat)
    (best : α)
    (hCover : ∀ a, lcb a ≤ value a ∧ value a ≤ ucb a)
    (hSep : SeparatesAt lcb ucb best) :
    ∀ a, a ≠ best → value a < value best := by
  intro a hNe
  have hA := hCover a
  have hBest := hCover best
  have hGap := hSep a hNe
  linarith

theorem separationOfGapAndWidth
    {α : Type}
    (value lcb ucb : α → Rat)
    (best : α)
    {gap : Rat}
    (hCover : ∀ a, lcb a ≤ value a ∧ value a ≤ ucb a)
    (hGap : ∀ a, a ≠ best → value a + gap ≤ value best)
    (hWidth : ∀ a, ucb a - lcb a < gap / 2) :
    SeparatesAt lcb ucb best := by
  intro a hNe
  have hA := hCover a
  have hBest := hCover best
  have hUpperSlack : ucb a - value a < gap / 2 := by
    have : ucb a - value a ≤ ucb a - lcb a := by linarith
    exact lt_of_le_of_lt this (hWidth a)
  have hLowerSlack : value best - lcb best < gap / 2 := by
    have : value best - lcb best ≤ ucb best - lcb best := by linarith
    exact lt_of_le_of_lt this (hWidth best)
  have hGapBest : value a + gap ≤ value best := hGap a hNe
  linarith

theorem identificationOfGapAndWidth
    {α : Type}
    (value lcb ucb : α → Rat)
    (best : α)
    {gap : Rat}
    (hCover : ∀ a, lcb a ≤ value a ∧ value a ≤ ucb a)
    (hGap : ∀ a, a ≠ best → value a + gap ≤ value best)
    (hWidth : ∀ a, ucb a - lcb a < gap / 2) :
    ∀ a, a ≠ best → value a < value best := by
  exact separationImpliesOptimality
    value lcb ucb best hCover
    (separationOfGapAndWidth value lcb ucb best hCover hGap hWidth)

theorem recIdentification
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (lcb ucb : Policy s k → Rat)
    (best : Policy s k)
    (hCover :
      ∀ pi,
        lcb pi ≤ recPolicyValue inst.nu inst.g pi ∧
          recPolicyValue inst.nu inst.g pi ≤ ucb pi)
    (hSep : SeparatesAt lcb ucb best) :
    ∀ pi, pi ≠ best → recPolicyValue inst.nu inst.g pi < recPolicyValue inst.nu inst.g best := by
  exact separationImpliesOptimality
    (recPolicyValue inst.nu inst.g) lcb ucb best hCover hSep

theorem recIdentificationOfGapAndWidth
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (lcb ucb : Policy s k → Rat)
    (best : Policy s k)
    {gap : Rat}
    (hCover :
      ∀ pi,
        lcb pi ≤ recPolicyValue inst.nu inst.g pi ∧
          recPolicyValue inst.nu inst.g pi ≤ ucb pi)
    (hGap :
      ∀ pi, pi ≠ best →
        recPolicyValue inst.nu inst.g pi + gap ≤ recPolicyValue inst.nu inst.g best)
    (hWidth : ∀ pi, ucb pi - lcb pi < gap / 2) :
    ∀ pi, pi ≠ best → recPolicyValue inst.nu inst.g pi < recPolicyValue inst.nu inst.g best := by
  exact identificationOfGapAndWidth
    (recPolicyValue inst.nu inst.g) lcb ucb best hCover hGap hWidth

theorem recIdentificationOfLocalWidth
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Vec s)
    (lower upper : Fin s → Vec k)
    (best : Policy s k)
    {gap c : Rat}
    (hCover :
      ∀ pi,
        policyLowerBound hatNu lower d pi ≤ recPolicyValue inst.nu inst.g pi ∧
          recPolicyValue inst.nu inst.g pi ≤ policyUpperBound hatNu upper d pi)
    (hGap :
      ∀ pi, pi ≠ best →
        recPolicyValue inst.nu inst.g pi + gap ≤ recPolicyValue inst.nu inst.g best)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu w)
    (hMass : ∑ w : Fin s, hatNu w = 1)
    (hLocalWidth : ∀ w x, upper w x - lower w x < c)
    (hBudget : c + 2 * contextError d < gap / 2) :
    ∀ pi, pi ≠ best → recPolicyValue inst.nu inst.g pi < recPolicyValue inst.nu inst.g best := by
  apply recIdentificationOfGapAndWidth
    inst
    (policyLowerBound hatNu lower d)
    (policyUpperBound hatNu upper d)
    best
    hCover
    hGap
  intro pi
  have hWidthLe :=
    policyIntervalWidth_le_of_normalizedWeights
      hatNu d lower upper pi hHatNuNonneg hMass
      (fun w x => le_of_lt (hLocalWidth w x))
  exact lt_of_le_of_lt hWidthLe hBudget

theorem trtIdentification
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (lcb ucb : Policy s k → Rat)
    (best : Policy s k)
    (hCover :
      ∀ pi,
        lcb pi ≤ strPolicyValue inst.nu inst.mu pi ∧
          strPolicyValue inst.nu inst.mu pi ≤ ucb pi)
    (hSep : SeparatesAt lcb ucb best) :
    ∀ pi, pi ≠ best → strPolicyValue inst.nu inst.mu pi < strPolicyValue inst.nu inst.mu best := by
  exact separationImpliesOptimality
    (strPolicyValue inst.nu inst.mu) lcb ucb best hCover hSep

theorem trtIdentificationOfGapAndWidth
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (lcb ucb : Policy s k → Rat)
    (best : Policy s k)
    {gap : Rat}
    (hCover :
      ∀ pi,
        lcb pi ≤ strPolicyValue inst.nu inst.mu pi ∧
          strPolicyValue inst.nu inst.mu pi ≤ ucb pi)
    (hGap :
      ∀ pi, pi ≠ best →
        strPolicyValue inst.nu inst.mu pi + gap ≤ strPolicyValue inst.nu inst.mu best)
    (hWidth : ∀ pi, ucb pi - lcb pi < gap / 2) :
    ∀ pi, pi ≠ best → strPolicyValue inst.nu inst.mu pi < strPolicyValue inst.nu inst.mu best := by
  exact identificationOfGapAndWidth
    (strPolicyValue inst.nu inst.mu) lcb ucb best hCover hGap hWidth

theorem trtIdentificationOfLocalWidth
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Vec s)
    (lower upper : Fin s → Vec k)
    (best : Policy s k)
    {gap c : Rat}
    (hCover :
      ∀ pi,
        policyLowerBound hatNu lower d pi ≤ strPolicyValue inst.nu inst.mu pi ∧
          strPolicyValue inst.nu inst.mu pi ≤ policyUpperBound hatNu upper d pi)
    (hGap :
      ∀ pi, pi ≠ best →
        strPolicyValue inst.nu inst.mu pi + gap ≤ strPolicyValue inst.nu inst.mu best)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu w)
    (hMass : ∑ w : Fin s, hatNu w = 1)
    (hLocalWidth : ∀ w x, upper w x - lower w x < c)
    (hBudget : c + 2 * contextError d < gap / 2) :
    ∀ pi, pi ≠ best → strPolicyValue inst.nu inst.mu pi < strPolicyValue inst.nu inst.mu best := by
  apply trtIdentificationOfGapAndWidth
    inst
    (policyLowerBound hatNu lower d)
    (policyUpperBound hatNu upper d)
    best
    hCover
    hGap
  intro pi
  have hWidthLe :=
    policyIntervalWidth_le_of_normalizedWeights
      hatNu d lower upper pi hHatNuNonneg hMass
      (fun w x => le_of_lt (hLocalWidth w x))
  exact lt_of_le_of_lt hWidthLe hBudget

end ObjectiveSpecificStatements

section ProbabilityLayer

open MeasureTheory

def AllPhaseCoverEvent {Ω α : Type}
    (value : α → Rat)
    (lcb ucb : Ω → Nat → α → Rat) : Set Ω :=
  {ω | ∀ r a, lcb ω r a ≤ value a ∧ value a ≤ ucb ω r a}

def CoverEvent {Ω α : Type}
    (value : α → Rat)
    (lcb ucb : Ω → α → Rat) : Set Ω :=
  {ω | ∀ a, lcb ω a ≤ value a ∧ value a ≤ ucb ω a}

def SeparationEvent {Ω α : Type}
    (lcb ucb : Ω → α → Rat)
    (best : α) : Set Ω :=
  {ω | SeparatesAt (lcb ω) (ucb ω) best}

def IdentificationEvent {Ω α : Type}
    (value : α → Rat)
    (best : α) : Set Ω :=
  fun _ => ∀ a, a ≠ best → value a < value best

theorem failureProbBound_of_subset
    {Ω : Type} [MeasurableSpace Ω]
    (μ : Measure Ω)
    {good target : Set Ω}
    (hSub : good ⊆ target)
    (ε : ENNReal)
    (hFail : μ goodᶜ ≤ ε) :
    μ targetᶜ ≤ ε := by
  have hComp : targetᶜ ⊆ goodᶜ := by
    intro ω hTarget hGood
    exact hTarget (hSub hGood)
  exact le_trans (measure_mono hComp) hFail

theorem subset_allPhaseCoverEvent_of_inference
    {Ω : Type}
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (good : Set Ω)
    (hatNu d : Ω → Nat → Vec s)
    (lower upper : Ω → Nat → Fin s → Vec k)
    (hHatNuNonneg : ∀ ω ∈ good, ∀ r w, 0 ≤ hatNu ω r w)
    (hNuClose : ∀ ω ∈ good, ∀ r w, |inst.nu w - hatNu ω r w| ≤ d ω r w)
    (hUnit : ∀ w x, 0 ≤ inst.mu w x ∧ inst.mu w x ≤ 1)
    (hLocal :
      ∀ ω ∈ good, ∀ r w x, lower ω r w x ≤ inst.mu w x ∧ inst.mu w x ≤ upper ω r w x) :
    good ⊆
      AllPhaseCoverEvent
        (strPolicyValue inst.nu inst.mu)
        (fun ω r pi => policyLowerBound (hatNu ω r) (lower ω r) (d ω r) pi)
        (fun ω r pi => policyUpperBound (hatNu ω r) (upper ω r) (d ω r) pi) := by
  intro ω hω
  exact inferenceValidity
    inst (hatNu ω) (d ω) (lower ω) (upper ω)
    (hHatNuNonneg ω hω) (hNuClose ω hω) hUnit (hLocal ω hω)

theorem subset_allPhaseCoverEvent_of_operationalInference
    {Ω : Type}
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (good : Set Ω)
    (hatNu d : Ω → Nat → Vec s)
    (lower upper : Ω → Nat → Fin s → Vec k)
    (hHatNuNonneg : ∀ ω ∈ good, ∀ r w, 0 ≤ hatNu ω r w)
    (hNuClose : ∀ ω ∈ good, ∀ r w, |inst.nu w - hatNu ω r w| ≤ d ω r w)
    (hUnit : ∀ w x, 0 ≤ inst.g w x ∧ inst.g w x ≤ 1)
    (hLocal :
      ∀ ω ∈ good, ∀ r w x, lower ω r w x ≤ inst.g w x ∧ inst.g w x ≤ upper ω r w x) :
    good ⊆
      AllPhaseCoverEvent
        (recPolicyValue inst.nu inst.g)
        (fun ω r pi => policyLowerBound (hatNu ω r) (lower ω r) (d ω r) pi)
        (fun ω r pi => policyUpperBound (hatNu ω r) (upper ω r) (d ω r) pi) := by
  intro ω hω
  exact operationalInferenceValidity
    inst (hatNu ω) (d ω) (lower ω) (upper ω)
    (hHatNuNonneg ω hω) (hNuClose ω hω) hUnit (hLocal ω hω)

theorem inferenceFailureProbBound
    {Ω : Type} [MeasurableSpace Ω]
    {s k : Nat}
    (μ : Measure Ω)
    (inst : FiniteContextInstance s k)
    (good : Set Ω)
    (hatNu d : Ω → Nat → Vec s)
    (lower upper : Ω → Nat → Fin s → Vec k)
    (hHatNuNonneg : ∀ ω ∈ good, ∀ r w, 0 ≤ hatNu ω r w)
    (hNuClose : ∀ ω ∈ good, ∀ r w, |inst.nu w - hatNu ω r w| ≤ d ω r w)
    (hUnit : ∀ w x, 0 ≤ inst.mu w x ∧ inst.mu w x ≤ 1)
    (hLocal :
      ∀ ω ∈ good, ∀ r w x, lower ω r w x ≤ inst.mu w x ∧ inst.mu w x ≤ upper ω r w x)
    (ε : ENNReal)
    (hFail : μ goodᶜ ≤ ε) :
    μ
      (AllPhaseCoverEvent
        (strPolicyValue inst.nu inst.mu)
        (fun ω r pi => policyLowerBound (hatNu ω r) (lower ω r) (d ω r) pi)
        (fun ω r pi => policyUpperBound (hatNu ω r) (upper ω r) (d ω r) pi))ᶜ ≤ ε := by
  apply failureProbBound_of_subset μ
  · exact subset_allPhaseCoverEvent_of_inference
      inst good hatNu d lower upper hHatNuNonneg hNuClose hUnit hLocal
  · exact hFail

theorem operationalInferenceFailureProbBound
    {Ω : Type} [MeasurableSpace Ω]
    {s k : Nat}
    (μ : Measure Ω)
    (inst : FiniteContextInstance s k)
    (good : Set Ω)
    (hatNu d : Ω → Nat → Vec s)
    (lower upper : Ω → Nat → Fin s → Vec k)
    (hHatNuNonneg : ∀ ω ∈ good, ∀ r w, 0 ≤ hatNu ω r w)
    (hNuClose : ∀ ω ∈ good, ∀ r w, |inst.nu w - hatNu ω r w| ≤ d ω r w)
    (hUnit : ∀ w x, 0 ≤ inst.g w x ∧ inst.g w x ≤ 1)
    (hLocal :
      ∀ ω ∈ good, ∀ r w x, lower ω r w x ≤ inst.g w x ∧ inst.g w x ≤ upper ω r w x)
    (ε : ENNReal)
    (hFail : μ goodᶜ ≤ ε) :
    μ
      (AllPhaseCoverEvent
        (recPolicyValue inst.nu inst.g)
        (fun ω r pi => policyLowerBound (hatNu ω r) (lower ω r) (d ω r) pi)
        (fun ω r pi => policyUpperBound (hatNu ω r) (upper ω r) (d ω r) pi))ᶜ ≤ ε := by
  apply failureProbBound_of_subset μ
  · exact subset_allPhaseCoverEvent_of_operationalInference
      inst good hatNu d lower upper hHatNuNonneg hNuClose hUnit hLocal
  · exact hFail

theorem subset_identificationEvent_of_cover_and_separation
    {Ω α : Type}
    (value : α → Rat)
    (lcb ucb : Ω → α → Rat)
    (best : α)
    (good : Set Ω)
    (hCover : good ⊆ CoverEvent value lcb ucb)
    (hSep : good ⊆ SeparationEvent lcb ucb best) :
    good ⊆ IdentificationEvent value best := by
  intro ω hω
  exact separationImpliesOptimality
    value (lcb ω) (ucb ω) best (hCover hω) (hSep hω)

theorem recIdentificationFailureProbBound
    {Ω : Type} [MeasurableSpace Ω]
    {s k : Nat}
    (μ : Measure Ω)
    (inst : FiniteContextInstance s k)
    (best : Policy s k)
    (good : Set Ω)
    (lcb ucb : Ω → Policy s k → Rat)
    (ε : ENNReal)
    (hCover : good ⊆ CoverEvent (recPolicyValue inst.nu inst.g) lcb ucb)
    (hSep : good ⊆ SeparationEvent lcb ucb best)
    (hFail : μ goodᶜ ≤ ε) :
    μ (IdentificationEvent (recPolicyValue inst.nu inst.g) best)ᶜ ≤ ε := by
  apply failureProbBound_of_subset μ
  · exact subset_identificationEvent_of_cover_and_separation
      (recPolicyValue inst.nu inst.g) lcb ucb best good hCover hSep
  · exact hFail

theorem trtIdentificationFailureProbBound
    {Ω : Type} [MeasurableSpace Ω]
    {s k : Nat}
    (μ : Measure Ω)
    (inst : FiniteContextInstance s k)
    (best : Policy s k)
    (good : Set Ω)
    (lcb ucb : Ω → Policy s k → Rat)
    (ε : ENNReal)
    (hCover : good ⊆ CoverEvent (strPolicyValue inst.nu inst.mu) lcb ucb)
    (hSep : good ⊆ SeparationEvent lcb ucb best)
    (hFail : μ goodᶜ ≤ ε) :
    μ (IdentificationEvent (strPolicyValue inst.nu inst.mu) best)ᶜ ≤ ε := by
  apply failureProbBound_of_subset μ
  · exact subset_identificationEvent_of_cover_and_separation
      (strPolicyValue inst.nu inst.mu) lcb ucb best good hCover hSep
  · exact hFail

end ProbabilityLayer

section ConcentrationLayer

open MeasureTheory ProbabilityTheory

theorem measureReal_biUnion_finset_le_of_bound
    {Ω ι : Type} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsFiniteMeasure μ]
    (s : Finset ι)
    (A : ι → Set Ω)
    (b : ι → ℝ)
    (hA : ∀ i ∈ s, μ.real (A i) ≤ b i) :
    μ.real (⋃ i ∈ s, A i) ≤ ∑ i ∈ s, b i := by
  refine (MeasureTheory.measureReal_biUnion_finset_le (μ := μ) s A).trans ?_
  exact Finset.sum_le_sum (fun i hi => hA i hi)

theorem measure_sum_range_centered_ge_le_of_iIndepFun_unitInterval
    {Ω : Type} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {X : ℕ → Ω → ℝ}
    (hIndep : iIndepFun X μ)
    {n : ℕ}
    (hMeas : ∀ i < n, AEMeasurable (X i) μ)
    (hRange : ∀ i < n, ∀ᵐ ω ∂μ, X i ω ∈ Set.Icc (0 : ℝ) 1)
    {ε : ℝ} (hε : 0 ≤ ε) :
    μ.real {ω | ε ≤ ∑ i ∈ Finset.range n, (X i ω - μ[X i])} ≤
      Real.exp (-ε ^ 2 / ((n : ℝ) / 2)) := by
  let c : NNReal := (2 ^ 2)⁻¹
  have hSubG :
      ∀ i < n, HasSubgaussianMGF (fun ω ↦ X i ω - μ[X i]) c μ := by
    intro i hi
    simpa using
      (ProbabilityTheory.hasSubgaussianMGF_of_mem_Icc (μ := μ) (X := X i) (a := (0 : ℝ)) (b := 1)
        (hMeas i hi) (hRange i hi))
  have hIndepCentered : iIndepFun (fun i ω ↦ X i ω - μ[X i]) μ := by
    simpa [Function.comp] using
      hIndep.comp (fun i x ↦ x - μ[X i]) (fun _ => by fun_prop)
  have hRaw :=
    ProbabilityTheory.HasSubgaussianMGF.measure_sum_range_ge_le_of_iIndepFun
      (μ := μ) (X := fun i ω ↦ X i ω - μ[X i]) (c := c)
      hIndepCentered hSubG hε
  have hc : (c : ℝ) = (1 / 4 : ℝ) := by
    dsimp [c]
    norm_num
  have hDenom : (2 : ℝ) * (n : ℝ) * (c : ℝ) = (n : ℝ) / 2 := by
    rw [hc]
    ring
  rw [hDenom] at hRaw
  simpa [c] using hRaw

theorem measure_empiricalMean_centered_ge_le_of_iIndepFun_unitInterval
    {Ω : Type} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {X : ℕ → Ω → ℝ}
    {n : ℕ}
    (hn : 0 < n)
    (hIndep : iIndepFun X μ)
    (hMeas : ∀ i < n, AEMeasurable (X i) μ)
    (hRange : ∀ i < n, ∀ᵐ ω ∂μ, X i ω ∈ Set.Icc (0 : ℝ) 1)
    {ε : ℝ} (hε : 0 ≤ ε) :
    μ.real {ω | ε ≤ (∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ)} ≤
      Real.exp (-2 * (n : ℝ) * ε ^ 2) := by
  let S : Ω → ℝ := fun ω => ∑ i ∈ Finset.range n, (X i ω - μ[X i])
  have hn' : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  have hε' : 0 ≤ (n : ℝ) * ε := by positivity
  have hRaw :=
    measure_sum_range_centered_ge_le_of_iIndepFun_unitInterval
      (μ := μ) (X := X) hIndep hMeas hRange (ε := (n : ℝ) * ε) hε'
  have hSet :
      {ω | (n : ℝ) * ε ≤ S ω} =
      {ω | ε ≤ S ω / (n : ℝ)} := by
    ext ω
    constructor <;> intro hω
    · exact (le_div_iff₀ hn').2 (by simpa [S, mul_comm] using hω)
    · have hMul : ε * (n : ℝ) ≤ S ω := (le_div_iff₀ hn').1 hω
      simpa [S, mul_comm] using hMul
  rw [← hSet]
  have hArg : -((n : ℝ) * ε) ^ 2 / ((n : ℝ) / 2) = -2 * (n : ℝ) * ε ^ 2 := by
    field_simp [hn0]
  simpa [S, hArg] using hRaw

theorem measure_empiricalMean_centered_le_neg_le_of_iIndepFun_unitInterval
    {Ω : Type} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {X : ℕ → Ω → ℝ}
    {n : ℕ}
    (hn : 0 < n)
    (hIndep : iIndepFun X μ)
    (hMeas : ∀ i < n, AEMeasurable (X i) μ)
    (hRange : ∀ i < n, ∀ᵐ ω ∂μ, X i ω ∈ Set.Icc (0 : ℝ) 1)
    {ε : ℝ} (hε : 0 ≤ ε) :
    μ.real {ω | ε ≤ -((∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ))} ≤
      Real.exp (-2 * (n : ℝ) * ε ^ 2) := by
  let Y : ℕ → Ω → ℝ := fun i ω => 1 - X i ω
  have hIndepY : iIndepFun Y μ := by
    simpa [Y, Function.comp] using
      hIndep.comp (fun _ x ↦ (1 : ℝ) - x) (fun _ => by fun_prop)
  have hMeasY : ∀ i < n, AEMeasurable (Y i) μ := by
    intro i hi
    simpa [Y] using (aemeasurable_const.sub (hMeas i hi))
  have hRangeY : ∀ i < n, ∀ᵐ ω ∂μ, Y i ω ∈ Set.Icc (0 : ℝ) 1 := by
    intro i hi
    filter_upwards [hRange i hi] with ω hω
    rcases hω with ⟨h0, h1⟩
    constructor <;> linarith
  have hRaw :=
    measure_empiricalMean_centered_ge_le_of_iIndepFun_unitInterval
      (μ := μ) (X := Y) hn hIndepY hMeasY hRangeY (ε := ε) hε
  have hIntY : ∀ i < n, μ[Y i] = 1 - μ[X i] := by
    intro i hi
    dsimp [Y]
    simpa using
      integral_sub (integrable_const (1 : ℝ))
        (Integrable.of_mem_Icc (0 : ℝ) 1 (hMeas i hi) (hRange i hi))
  have hSet :
      {ω | ε ≤ (∑ i ∈ Finset.range n, (Y i ω - μ[Y i])) / (n : ℝ)} =
      {ω | ε ≤ -((∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ))} := by
    ext ω
    let lhs : ℝ := (∑ i ∈ Finset.range n, (Y i ω - μ[Y i])) / (n : ℝ)
    let rhs : ℝ := -((∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ))
    have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
    have hCenter : lhs = rhs := by
      have hSum :
          ∑ i ∈ Finset.range n, (Y i ω - μ[Y i]) =
            -∑ i ∈ Finset.range n, (X i ω - μ[X i]) := by
        calc
          ∑ i ∈ Finset.range n, (Y i ω - μ[Y i])
              = ∑ i ∈ Finset.range n, (-(X i ω - μ[X i])) := by
                  refine Finset.sum_congr rfl ?_
                  intro i hi
                  have hi' : i < n := Finset.mem_range.mp hi
                  rw [hIntY i hi']
                  dsimp [Y]
                  ring
          _ = -∑ i ∈ Finset.range n, (X i ω - μ[X i]) := by
                simp
      dsimp [lhs, rhs]
      calc
        (∑ i ∈ Finset.range n, (Y i ω - μ[Y i])) / (n : ℝ)
            = (-∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ) := by
                rw [hSum]
        _ = -((∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ)) := by
              ring
    constructor <;> intro hω
    · change ε ≤ lhs at hω
      change ε ≤ rhs
      simpa [hCenter] using hω
    · change ε ≤ rhs at hω
      change ε ≤ lhs
      simpa [hCenter] using hω
  rw [hSet] at hRaw
  exact hRaw

theorem measure_abs_empiricalMean_centered_ge_le_of_iIndepFun_unitInterval
    {Ω : Type} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {X : ℕ → Ω → ℝ}
    {n : ℕ}
    (hn : 0 < n)
    (hIndep : iIndepFun X μ)
    (hMeas : ∀ i < n, AEMeasurable (X i) μ)
    (hRange : ∀ i < n, ∀ᵐ ω ∂μ, X i ω ∈ Set.Icc (0 : ℝ) 1)
    {ε : ℝ} (hε : 0 ≤ ε) :
    μ.real {ω | ε ≤ |(∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ)|} ≤
      2 * Real.exp (-2 * (n : ℝ) * ε ^ 2) := by
  let S : Ω → ℝ := fun ω => (∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ)
  let A : Set Ω := {ω | ε ≤ S ω}
  let B : Set Ω := {ω | ε ≤ -S ω}
  have hSub : {ω | ε ≤ |S ω|} ⊆ A ∪ B := by
    intro ω hω
    by_cases hS : 0 ≤ S ω
    · left
      change ε ≤ S ω
      simpa [abs_of_nonneg hS] using hω
    · right
      have hS' : S ω ≤ 0 := le_of_not_ge hS
      change ε ≤ -S ω
      simpa [abs_of_nonpos hS'] using hω
  have hA : μ.real A ≤ Real.exp (-2 * (n : ℝ) * ε ^ 2) := by
    simpa [A, S] using
      measure_empiricalMean_centered_ge_le_of_iIndepFun_unitInterval
        (μ := μ) (X := X) hn hIndep hMeas hRange (ε := ε) hε
  have hB : μ.real B ≤ Real.exp (-2 * (n : ℝ) * ε ^ 2) := by
    simpa [B, S] using
      measure_empiricalMean_centered_le_neg_le_of_iIndepFun_unitInterval
        (μ := μ) (X := X) hn hIndep hMeas hRange (ε := ε) hε
  calc
    μ.real {ω | ε ≤ |S ω|} ≤ μ.real (A ∪ B) := MeasureTheory.measureReal_mono hSub
    _ ≤ μ.real A + μ.real B := MeasureTheory.measureReal_union_le _ _
    _ ≤ Real.exp (-2 * (n : ℝ) * ε ^ 2) + Real.exp (-2 * (n : ℝ) * ε ^ 2) :=
      add_le_add hA hB
    _ = 2 * Real.exp (-2 * (n : ℝ) * ε ^ 2) := by ring

theorem measure_abs_empiricalMean_sub_mean_ge_le_of_iIndepFun_unitInterval
    {Ω : Type} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {X : ℕ → Ω → ℝ}
    {n : ℕ}
    (hn : 0 < n)
    (hIndep : iIndepFun X μ)
    (hMeas : ∀ i < n, AEMeasurable (X i) μ)
    (hRange : ∀ i < n, ∀ᵐ ω ∂μ, X i ω ∈ Set.Icc (0 : ℝ) 1)
    {m ε : ℝ}
    (hMean : ∀ i < n, μ[X i] = m)
    (hε : 0 ≤ ε) :
    μ.real {ω | ε ≤ |(∑ i ∈ Finset.range n, X i ω) / (n : ℝ) - m|} ≤
      2 * Real.exp (-2 * (n : ℝ) * ε ^ 2) := by
  have hRaw :=
    measure_abs_empiricalMean_centered_ge_le_of_iIndepFun_unitInterval
      (μ := μ) (X := X) hn hIndep hMeas hRange (ε := ε) hε
  have hSet :
      {ω | ε ≤ |(∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ)|} =
      {ω | ε ≤ |(∑ i ∈ Finset.range n, X i ω) / (n : ℝ) - m|} := by
    ext ω
    let lhs : ℝ := (∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ)
    let rhs : ℝ := (∑ i ∈ Finset.range n, X i ω) / (n : ℝ) - m
    have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
    have hSumInt : ∑ i ∈ Finset.range n, μ[X i] = (n : ℝ) * m := by
      calc
        ∑ i ∈ Finset.range n, μ[X i] = ∑ i ∈ Finset.range n, m := by
          refine Finset.sum_congr rfl ?_
          intro i hi
          exact hMean i (Finset.mem_range.mp hi)
        _ = (n : ℝ) * m := by simp [mul_comm]
    have hCenter : lhs = rhs := by
      dsimp [lhs, rhs]
      calc
        (∑ i ∈ Finset.range n, (X i ω - μ[X i])) / (n : ℝ)
            = ((∑ i ∈ Finset.range n, X i ω) - ∑ i ∈ Finset.range n, μ[X i]) / (n : ℝ) := by
                rw [Finset.sum_sub_distrib]
        _ = ((∑ i ∈ Finset.range n, X i ω) - (n : ℝ) * m) / (n : ℝ) := by
              rw [hSumInt]
        _ = (∑ i ∈ Finset.range n, X i ω) / (n : ℝ) - m := by
              field_simp [hn0]
    constructor <;> intro hω
    · change ε ≤ |lhs| at hω
      change ε ≤ |rhs|
      simpa [hCenter] using hω
    · change ε ≤ |rhs| at hω
      change ε ≤ |lhs|
      simpa [hCenter] using hω
  rw [hSet] at hRaw
  exact hRaw

theorem measure_exists_abs_empiricalMean_sub_mean_ge_le_of_iIndepFun_unitInterval
    {Ω α : Type} [MeasurableSpace Ω] [Fintype α]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {X : α → ℕ → Ω → ℝ}
    {n : ℕ}
    (hn : 0 < n)
    (hIndep : ∀ a, iIndepFun (X a) μ)
    (hMeas : ∀ a i, i < n → AEMeasurable (X a i) μ)
    (hRange : ∀ a i, i < n → ∀ᵐ ω ∂μ, X a i ω ∈ Set.Icc (0 : ℝ) 1)
    {m : α → ℝ} {ε : ℝ}
    (hMean : ∀ a i, i < n → μ[X a i] = m a)
    (hε : 0 ≤ ε) :
    μ.real {ω | ∃ a, ε ≤ |(∑ i ∈ Finset.range n, X a i ω) / (n : ℝ) - m a|} ≤
      (Fintype.card α : ℝ) * (2 * Real.exp (-2 * (n : ℝ) * ε ^ 2)) := by
  classical
  let A : α → Set Ω := fun a => {ω | ε ≤ |(∑ i ∈ Finset.range n, X a i ω) / (n : ℝ) - m a|}
  have hUnion :
      {ω | ∃ a, ε ≤ |(∑ i ∈ Finset.range n, X a i ω) / (n : ℝ) - m a|} = ⋃ a, A a := by
    ext ω
    simp [A]
  rw [hUnion]
  refine (MeasureTheory.measureReal_iUnion_fintype_le (μ := μ) A).trans ?_
  calc
    ∑ a, μ.real (A a) ≤ ∑ a, 2 * Real.exp (-2 * (n : ℝ) * ε ^ 2) := by
      refine Finset.sum_le_sum ?_
      intro a ha
      exact measure_abs_empiricalMean_sub_mean_ge_le_of_iIndepFun_unitInterval
        (μ := μ) (X := X a) hn (hIndep a) (hMeas a) (hRange a) (m := m a) (hMean a) hε
    _ = (Fintype.card α : ℝ) * (2 * Real.exp (-2 * (n : ℝ) * ε ^ 2)) := by
      simp [mul_comm, mul_left_comm]

theorem measure_forall_abs_empiricalMean_sub_mean_lt_compl_le_of_iIndepFun_unitInterval
    {Ω α : Type} [MeasurableSpace Ω] [Fintype α]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {X : α → ℕ → Ω → ℝ}
    {n : ℕ}
    (hn : 0 < n)
    (hIndep : ∀ a, iIndepFun (X a) μ)
    (hMeas : ∀ a i, i < n → AEMeasurable (X a i) μ)
    (hRange : ∀ a i, i < n → ∀ᵐ ω ∂μ, X a i ω ∈ Set.Icc (0 : ℝ) 1)
    {m : α → ℝ} {ε : ℝ}
    (hMean : ∀ a i, i < n → μ[X a i] = m a)
    (hε : 0 ≤ ε) :
    μ.real ({ω | ∀ a, |(∑ i ∈ Finset.range n, X a i ω) / (n : ℝ) - m a| < ε}ᶜ) ≤
      (Fintype.card α : ℝ) * (2 * Real.exp (-2 * (n : ℝ) * ε ^ 2)) := by
  simpa [Set.compl_setOf, not_forall, not_lt] using
    measure_exists_abs_empiricalMean_sub_mean_ge_le_of_iIndepFun_unitInterval
      (μ := μ) (X := X) hn hIndep hMeas hRange (m := m) hMean hε

end ConcentrationLayer

section ExactPhaseBudgetLayer

open MeasureTheory ProbabilityTheory

noncomputable def phaseFailureBudget (δ : ℝ) (r : Nat) : ℝ :=
  6 * δ / (Real.pi ^ 2 * (r + 1 : ℝ) ^ 2)

theorem phaseFailureBudget_nonneg {δ : ℝ} (hδ : 0 ≤ δ) (r : Nat) :
    0 ≤ phaseFailureBudget δ r := by
  unfold phaseFailureBudget
  positivity

theorem phaseFailureBudget_pos {δ : ℝ} (hδ : 0 < δ) (r : Nat) :
    0 < phaseFailureBudget δ r := by
  unfold phaseFailureBudget
  positivity

theorem phaseFailureBudget_le_self {δ : ℝ} (hδ : 0 ≤ δ) (r : Nat) :
    phaseFailureBudget δ r ≤ δ := by
  have hpi : (6 : ℝ) ≤ Real.pi ^ 2 := by
    nlinarith [Real.pi_gt_three]
  have hr : (1 : ℝ) ≤ (r + 1 : ℝ) ^ 2 := by
    have hr' : (1 : ℝ) ≤ (r + 1 : ℝ) := by
      exact_mod_cast Nat.succ_le_succ (Nat.zero_le r)
    nlinarith
  have hden : 0 < Real.pi ^ 2 * (r + 1 : ℝ) ^ 2 := by positivity
  have hfrac : 6 / (Real.pi ^ 2 * (r + 1 : ℝ) ^ 2) ≤ 1 := by
    exact (div_le_iff₀ hden).2 (by nlinarith)
  calc
    phaseFailureBudget δ r
      = δ * (6 / (Real.pi ^ 2 * (r + 1 : ℝ) ^ 2)) := by
          unfold phaseFailureBudget
          ring
    _ ≤ δ * 1 := by
      exact mul_le_mul_of_nonneg_left hfrac hδ
    _ = δ := by ring

theorem hasSum_inv_succ_sq :
    HasSum (fun r : ℕ => (1 : ℝ) / (r + 1 : ℝ) ^ 2) (Real.pi ^ 2 / 6) := by
  have hz := hasSum_zeta_two
  rw [← hasSum_nat_add_iff' 1] at hz
  simpa using hz

theorem hasSum_phaseFailureBudget (δ : ℝ) :
    HasSum (phaseFailureBudget δ) δ := by
  have hz := hasSum_inv_succ_sq
  have hscaled := hz.mul_left (6 * δ / Real.pi ^ 2)
  have hpi : Real.pi ^ 2 ≠ 0 := by
    exact pow_ne_zero 2 Real.pi_ne_zero
  convert hscaled using 1
  · funext r
    unfold phaseFailureBudget
    field_simp [hpi]
  · field_simp [hpi]

theorem tsum_phaseFailureBudget (δ : ℝ) :
    ∑' r, phaseFailureBudget δ r = δ :=
  (hasSum_phaseFailureBudget δ).tsum_eq

theorem measure_iUnion_le_phaseFailureBudget
    {Ω : Type} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    (E : ℕ → Set Ω)
    {δ : ℝ}
    (hδ : 0 ≤ δ)
    (hPhase : ∀ r, μ (E r) ≤ ENNReal.ofReal (phaseFailureBudget δ r)) :
    μ (⋃ r, E r) ≤ ENNReal.ofReal δ := by
  have hSum : Summable (phaseFailureBudget δ) :=
    (hasSum_phaseFailureBudget δ).summable
  calc
    μ (⋃ r, E r) ≤ ∑' r, μ (E r) :=
      MeasureTheory.measure_iUnion_le E
    _ ≤ ∑' r, ENNReal.ofReal (phaseFailureBudget δ r) :=
      ENNReal.tsum_le_tsum hPhase
    _ = ENNReal.ofReal (∑' r, phaseFailureBudget δ r) := by
      symm
      exact ENNReal.ofReal_tsum_of_nonneg (phaseFailureBudget_nonneg hδ) hSum
    _ = ENNReal.ofReal δ := by rw [tsum_phaseFailureBudget]

def AllPhaseEvent {Ω : Type} (E : ℕ → Set Ω) : Set Ω :=
  {ω | ∀ r, ω ∈ E r}

theorem allPhaseFailureProbBound_of_phaseFailureBudget
    {Ω : Type} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    (E : ℕ → Set Ω)
    {δ : ℝ}
    (hδ : 0 ≤ δ)
    (hPhase : ∀ r, μ (E r)ᶜ ≤ ENNReal.ofReal (phaseFailureBudget δ r)) :
    μ (AllPhaseEvent E)ᶜ ≤ ENNReal.ofReal δ := by
  have hSub : (AllPhaseEvent E)ᶜ ⊆ ⋃ r, (E r)ᶜ := by
    intro ω hω
    simp only [AllPhaseEvent, Set.mem_setOf_eq, Set.mem_compl_iff, not_forall] at hω
    rcases hω with ⟨r, hr⟩
    exact Set.mem_iUnion.2 ⟨r, hr⟩
  calc
    μ (AllPhaseEvent E)ᶜ ≤ μ (⋃ r, (E r)ᶜ) :=
      MeasureTheory.measure_mono hSub
    _ ≤ ENNReal.ofReal δ :=
      measure_iUnion_le_phaseFailureBudget μ (fun r => (E r)ᶜ) hδ hPhase

def UniformDeviationEvent
    {Ω α : Type} [Fintype α]
    (X : α → ℕ → Ω → ℝ)
    (p : α → ℝ)
    (n : Nat)
    (ε : ℝ) : Set Ω :=
  {ω | ∀ a, |(∑ i ∈ Finset.range n, X a i ω) / (n : ℝ) - p a| < ε}

def VisitCountLowerEvent
    {Ω α : Type} [Fintype α]
    (X : α → ℕ → Ω → ℝ)
    (n : Nat)
    (c : ℝ) : Set Ω :=
  {ω | ∀ a, c * (n : ℝ) ≤ ∑ i ∈ Finset.range n, X a i ω}

def AllPhaseVisitCountLowerEvent
    {Ω α : Type} [Fintype α]
    (X : ℕ → α → ℕ → Ω → ℝ)
    (n : ℕ → Nat)
    (c : ℕ → ℝ) : Set Ω :=
  AllPhaseEvent (fun r => VisitCountLowerEvent (X r) (n r) (c r))

theorem subset_visitCountLowerEvent_of_uniformDeviation
    {Ω α : Type} [Fintype α]
    {X : α → ℕ → Ω → ℝ}
    {p : α → ℝ}
    {n : Nat}
    (hn : 0 < n)
    {pmin ε : ℝ}
    (hLower : ∀ a, pmin ≤ p a)
    (hSmall : ε ≤ pmin / 2) :
    UniformDeviationEvent X p n ε ⊆
      VisitCountLowerEvent X n (pmin / 2) := by
  intro ω hω a
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hDev := abs_lt.mp (hω a)
  have hMeanLower : pmin / 2 ≤ (∑ i ∈ Finset.range n, X a i ω) / (n : ℝ) := by
    linarith [hLower a, hSmall, hDev.1]
  exact (le_div_iff₀ hn').1 hMeanLower

theorem visitCountLowerFailureProbBound
    {Ω α : Type} [MeasurableSpace Ω] [Fintype α]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {X : α → ℕ → Ω → ℝ}
    {n : Nat}
    (hn : 0 < n)
    (hIndep : ∀ a, iIndepFun (X a) μ)
    (hMeas : ∀ a i, i < n → AEMeasurable (X a i) μ)
    (hRange : ∀ a i, i < n → ∀ᵐ ω ∂μ, X a i ω ∈ Set.Icc (0 : ℝ) 1)
    {p : α → ℝ}
    {pmin ε : ℝ}
    (hMean : ∀ a i, i < n → μ[X a i] = p a)
    (hLower : ∀ a, pmin ≤ p a)
    (hε : 0 ≤ ε)
    (hSmall : ε ≤ pmin / 2) :
    μ.real (VisitCountLowerEvent X n (pmin / 2))ᶜ ≤
      (Fintype.card α : ℝ) * (2 * Real.exp (-2 * (n : ℝ) * ε ^ 2)) := by
  have hSub :
      UniformDeviationEvent X p n ε ⊆
        VisitCountLowerEvent X n (pmin / 2) :=
    subset_visitCountLowerEvent_of_uniformDeviation hn hLower hSmall
  have hComp :
      (VisitCountLowerEvent X n (pmin / 2))ᶜ ⊆
        (UniformDeviationEvent X p n ε)ᶜ := by
    intro ω hω hGood
    exact hω (hSub hGood)
  calc
    μ.real (VisitCountLowerEvent X n (pmin / 2))ᶜ
      ≤ μ.real (UniformDeviationEvent X p n ε)ᶜ :=
        MeasureTheory.measureReal_mono hComp
    _ ≤ (Fintype.card α : ℝ) * (2 * Real.exp (-2 * (n : ℝ) * ε ^ 2)) := by
      simpa [UniformDeviationEvent, Set.compl_setOf, not_forall, not_lt] using
        measure_forall_abs_empiricalMean_sub_mean_lt_compl_le_of_iIndepFun_unitInterval
          (μ := μ) (X := X) hn hIndep hMeas hRange (m := p) hMean hε

theorem visitCountLowerFailureProbBound_of_phaseBudget
    {Ω α : Type} [MeasurableSpace Ω] [Fintype α]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {X : α → ℕ → Ω → ℝ}
    {n r : Nat}
    (hn : 0 < n)
    (hIndep : ∀ a, iIndepFun (X a) μ)
    (hMeas : ∀ a i, i < n → AEMeasurable (X a i) μ)
    (hRange : ∀ a i, i < n → ∀ᵐ ω ∂μ, X a i ω ∈ Set.Icc (0 : ℝ) 1)
    {p : α → ℝ}
    {pmin ε δ : ℝ}
    (hMean : ∀ a i, i < n → μ[X a i] = p a)
    (hLower : ∀ a, pmin ≤ p a)
    (hε : 0 ≤ ε)
    (hSmall : ε ≤ pmin / 2)
    (hTail :
      (Fintype.card α : ℝ) * (2 * Real.exp (-2 * (n : ℝ) * ε ^ 2)) ≤ phaseFailureBudget δ r) :
    μ.real (VisitCountLowerEvent X n (pmin / 2))ᶜ ≤ phaseFailureBudget δ r := by
  exact (visitCountLowerFailureProbBound
    μ hn hIndep hMeas hRange hMean hLower hε hSmall).trans hTail

theorem allPhaseVisitCountLowerFailureProbBound_of_phaseBudget
    {Ω α : Type} [MeasurableSpace Ω] [Fintype α]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X : ℕ → α → ℕ → Ω → ℝ)
    (n : ℕ → Nat)
    (pmin : ℕ → ℝ)
    {δ : ℝ}
    (hδ : 0 ≤ δ)
    (hPhase :
      ∀ r,
        μ.real (VisitCountLowerEvent (X r) (n r) (pmin r / 2))ᶜ ≤ phaseFailureBudget δ r) :
    μ (AllPhaseVisitCountLowerEvent X n (fun r => pmin r / 2))ᶜ ≤ ENNReal.ofReal δ := by
  have hPhaseENN :
      ∀ r,
        μ (VisitCountLowerEvent (X r) (n r) (pmin r / 2))ᶜ ≤
          ENNReal.ofReal (phaseFailureBudget δ r) := by
    intro r
    rw [← MeasureTheory.ofReal_measureReal
      (μ := μ) (s := (VisitCountLowerEvent (X r) (n r) (pmin r / 2))ᶜ)]
    exact ENNReal.ofReal_le_ofReal (hPhase r)
  simpa [AllPhaseVisitCountLowerEvent] using
    allPhaseFailureProbBound_of_phaseFailureBudget
      μ
      (fun r => VisitCountLowerEvent (X r) (n r) (pmin r / 2))
      hδ
      hPhaseENN

noncomputable def visitCountPhaseLog
    {α : Type} [Fintype α] [Nonempty α]
    (δ : ℝ) (r : Nat) : ℝ :=
  Real.log (2 * (Fintype.card α : ℝ) / phaseFailureBudget δ r)

theorem visitCountLowerFailureProbBound_of_exactThreshold
    {Ω α : Type} [MeasurableSpace Ω] [Fintype α] [Nonempty α]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {X : α → ℕ → Ω → ℝ}
    {n r : Nat}
    (hn : 0 < n)
    (hIndep : ∀ a, iIndepFun (X a) μ)
    (hMeas : ∀ a i, i < n → AEMeasurable (X a i) μ)
    (hRange : ∀ a i, i < n → ∀ᵐ ω ∂μ, X a i ω ∈ Set.Icc (0 : ℝ) 1)
    {p : α → ℝ}
    {pmin δ : ℝ}
    (hMean : ∀ a i, i < n → μ[X a i] = p a)
    (hLower : ∀ a, pmin ≤ p a)
    (hpmin : 0 < pmin)
    (hδ : 0 < δ)
    (hThreshold :
      2 * visitCountPhaseLog (α := α) δ r / pmin ^ 2 ≤ (n : ℝ)) :
    μ.real (VisitCountLowerEvent X n (pmin / 2))ᶜ ≤ phaseFailureBudget δ r := by
  have hε : 0 ≤ pmin / 2 := by positivity
  have hSmall : pmin / 2 ≤ pmin / 2 := le_rfl
  apply visitCountLowerFailureProbBound_of_phaseBudget
    (μ := μ) (X := X) (n := n) (r := r) (p := p) (pmin := pmin) (ε := pmin / 2)
    hn hIndep hMeas hRange hMean hLower hε hSmall
  have hp2 : 0 < pmin ^ 2 := sq_pos_of_pos hpmin
  have hp2ne : pmin ^ 2 ≠ 0 := by linarith
  have hThreshold' :
      2 * visitCountPhaseLog (α := α) δ r ≤ (n : ℝ) * pmin ^ 2 := by
    have hMul :=
      mul_le_mul_of_nonneg_right hThreshold (by positivity : 0 ≤ pmin ^ 2)
    simpa [div_eq_mul_inv, hp2ne, mul_assoc, mul_left_comm, mul_comm] using hMul
  have hLog :
      visitCountPhaseLog (α := α) δ r ≤ (n : ℝ) * pmin ^ 2 / 2 := by
    linarith
  have hcardPos : 0 < (Fintype.card α : ℝ) := by
    exact_mod_cast Fintype.card_pos_iff.mpr inferInstance
  have hcardNe : (Fintype.card α : ℝ) ≠ 0 := by linarith
  have hBudgetPos : 0 < phaseFailureBudget δ r := phaseFailureBudget_pos hδ r
  have hArgPos : 0 < 2 * (Fintype.card α : ℝ) / phaseFailureBudget δ r := by
    positivity
  have hExp :
      Real.exp (-(n : ℝ) * pmin ^ 2 / 2) ≤
        Real.exp (-visitCountPhaseLog (α := α) δ r) := by
    exact Real.exp_le_exp.mpr (by linarith)
  calc
    (Fintype.card α : ℝ) * (2 * Real.exp (-2 * (n : ℝ) * (pmin / 2) ^ 2))
      = (Fintype.card α : ℝ) * (2 * Real.exp (-(n : ℝ) * pmin ^ 2 / 2)) := by
          congr 2
          ring_nf
    _ ≤ (Fintype.card α : ℝ) * (2 * Real.exp (-visitCountPhaseLog (α := α) δ r)) := by
          have hMul :
              2 * Real.exp (-(n : ℝ) * pmin ^ 2 / 2) ≤
                2 * Real.exp (-visitCountPhaseLog (α := α) δ r) :=
            mul_le_mul_of_nonneg_left hExp (by positivity)
          exact mul_le_mul_of_nonneg_left hMul (by positivity)
    _ = phaseFailureBudget δ r := by
          unfold visitCountPhaseLog
          rw [Real.exp_neg, Real.exp_log hArgPos]
          field_simp [hcardNe, hBudgetPos.ne']

theorem allPhaseVisitCountLowerFailureProbBound_of_exactThreshold
    {Ω α : Type} [MeasurableSpace Ω] [Fintype α] [Nonempty α]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X : ℕ → α → ℕ → Ω → ℝ)
    (n : ℕ → Nat)
    (p : ℕ → α → ℝ)
    (pmin : ℕ → ℝ)
    {δ : ℝ}
    (hδ : 0 < δ)
    (hn : ∀ r, 0 < n r)
    (hIndep : ∀ r a, iIndepFun (X r a) μ)
    (hMeas : ∀ r a i, i < n r → AEMeasurable (X r a i) μ)
    (hRange : ∀ r a i, i < n r → ∀ᵐ ω ∂μ, X r a i ω ∈ Set.Icc (0 : ℝ) 1)
    (hMean : ∀ r a i, i < n r → μ[X r a i] = p r a)
    (hLower : ∀ r a, pmin r ≤ p r a)
    (hpmin : ∀ r, 0 < pmin r)
    (hThreshold :
      ∀ r, 2 * visitCountPhaseLog (α := α) δ r / (pmin r) ^ 2 ≤ (n r : ℝ)) :
    μ (AllPhaseVisitCountLowerEvent X n (fun r => pmin r / 2))ᶜ ≤ ENNReal.ofReal δ := by
  refine allPhaseVisitCountLowerFailureProbBound_of_phaseBudget μ X n pmin (le_of_lt hδ) ?_
  intro r
  exact visitCountLowerFailureProbBound_of_exactThreshold
    (μ := μ) (X := X r) (n := n r) (r := r) (p := p r)
    (hn r)
    (fun a => hIndep r a)
    (fun a i hi => hMeas r a i hi)
    (fun a i hi => hRange r a i hi)
    (fun a i hi => hMean r a i hi)
    (fun a => hLower r a)
    (hpmin r)
    hδ
    (hThreshold r)

end ExactPhaseBudgetLayer

section PaperLevelGuarantees

open MeasureTheory

def ContextFrequencyConcentrationEvent
    {Ω : Type} {s : Nat}
    (nu : Vec s)
    (hatNu : Ω → Nat → Vec s)
    (d : Ω → Nat → Vec s) : Set Ω :=
  {ω | ∀ r w, |hatNu ω r w - nu w| ≤ d ω r w}

def ComplianceConcentrationEvent
    {Ω : Type} {s k : Nat}
    (p : Fin s → Matrix k k)
    (hatP : Ω → Nat → Fin s → Matrix k k)
    (a : Ω → Nat → Fin s → Fin k → Rat)
    (nObs : Ω → Nat → Fin s → Fin k → Nat) : Set Ω :=
  {ω | ∀ r w z, 0 < nObs ω r w z →
      matRowAbsSum (matSub (hatP ω r w) (p w)) z ≤ a ω r w z}

def OutcomeConcentrationEvent
    {Ω : Type} {s k : Nat}
    (g : Fin s → Vec k)
    (hatG : Ω → Nat → Fin s → Vec k)
    (b : Ω → Nat → Fin s → Fin k → Rat)
    (nObs : Ω → Nat → Fin s → Fin k → Nat) : Set Ω :=
  {ω | ∀ r w z, 0 < nObs ω r w z →
      |hatG ω r w z - g w z| ≤ b ω r w z}

def SimultaneousConcentrationEvent
    {Ω : Type} {s k : Nat}
    (nu : Vec s)
    (hatNu : Ω → Nat → Vec s)
    (d : Ω → Nat → Vec s)
    (p : Fin s → Matrix k k)
    (hatP : Ω → Nat → Fin s → Matrix k k)
    (a : Ω → Nat → Fin s → Fin k → Rat)
    (g : Fin s → Vec k)
    (hatG : Ω → Nat → Fin s → Vec k)
    (b : Ω → Nat → Fin s → Fin k → Rat)
    (nObs : Ω → Nat → Fin s → Fin k → Nat) : Set Ω :=
  ContextFrequencyConcentrationEvent nu hatNu d ∩
    ComplianceConcentrationEvent p hatP a nObs ∩
    OutcomeConcentrationEvent g hatG b nObs

theorem simultaneousConcentration
    {Ω : Type} [MeasurableSpace Ω]
    {s k : Nat}
    (μ : Measure Ω)
    (nu : Vec s)
    (hatNu : Ω → Nat → Vec s)
    (d : Ω → Nat → Vec s)
    (p : Fin s → Matrix k k)
    (hatP : Ω → Nat → Fin s → Matrix k k)
    (a : Ω → Nat → Fin s → Fin k → Rat)
    (g : Fin s → Vec k)
    (hatG : Ω → Nat → Fin s → Vec k)
    (b : Ω → Nat → Fin s → Fin k → Rat)
    (nObs : Ω → Nat → Fin s → Fin k → Nat)
    (epsNu epsP epsG : ENNReal)
    (hNuFail :
      μ (ContextFrequencyConcentrationEvent nu hatNu d)ᶜ ≤ epsNu)
    (hPFail :
      μ (ComplianceConcentrationEvent p hatP a nObs)ᶜ ≤ epsP)
    (hGFail :
      μ (OutcomeConcentrationEvent g hatG b nObs)ᶜ ≤ epsG) :
    μ (SimultaneousConcentrationEvent nu hatNu d p hatP a g hatG b nObs)ᶜ ≤
      epsNu + epsP + epsG := by
  classical
  let ENu : Set Ω := ContextFrequencyConcentrationEvent nu hatNu d
  let EP : Set Ω := ComplianceConcentrationEvent p hatP a nObs
  let EG : Set Ω := OutcomeConcentrationEvent g hatG b nObs
  have hSub :
      (SimultaneousConcentrationEvent nu hatNu d p hatP a g hatG b nObs)ᶜ ⊆
        ENuᶜ ∪ (EPᶜ ∪ EGᶜ) := by
    intro ω hω
    by_cases hNu : ω ∈ ENu
    · by_cases hP : ω ∈ EP
      · by_cases hG : ω ∈ EG
        · exfalso
          exact hω (by
            simpa [SimultaneousConcentrationEvent, ENu, EP, EG] using
              (show ω ∈ (ENu ∩ EP) ∩ EG from ⟨⟨hNu, hP⟩, hG⟩))
        · exact Or.inr (Or.inr hG)
      · exact Or.inr (Or.inl hP)
    · exact Or.inl hNu
  calc
    μ (SimultaneousConcentrationEvent nu hatNu d p hatP a g hatG b nObs)ᶜ ≤
        μ (ENuᶜ ∪ (EPᶜ ∪ EGᶜ)) :=
      measure_mono hSub
    _ ≤ μ ENuᶜ + μ (EPᶜ ∪ EGᶜ) :=
      measure_union_le _ _
    _ ≤ μ ENuᶜ + (μ EPᶜ + μ EGᶜ) := by
      exact add_le_add le_rfl (measure_union_le (EPᶜ) (EGᶜ))
    _ ≤ epsNu + (epsP + epsG) := by
      exact add_le_add hNuFail (add_le_add hPFail hGFail)
    _ = epsNu + epsP + epsG := by rw [add_assoc]

def ObjectiveSpecificGuaranteesEvent
    {Ω : Type} {s k : Nat}
    (inst : FiniteContextInstance s k)
    (infLcb infUcb : Ω → Nat → Policy s k → Rat)
    (bestRec : Policy s k)
    (bestTrt : Policy s k) : Set Ω :=
  AllPhaseCoverEvent (strPolicyValue inst.nu inst.mu) infLcb infUcb ∩
    IdentificationEvent (recPolicyValue inst.nu inst.g) bestRec ∩
    IdentificationEvent (strPolicyValue inst.nu inst.mu) bestTrt

theorem objectiveSpecificGuarantees
    {Ω : Type} [MeasurableSpace Ω]
    {s k : Nat}
    (μ : Measure Ω)
    (inst : FiniteContextInstance s k)
    (goodInf : Set Ω)
    (hatNu d : Ω → Nat → Vec s)
    (infLower infUpper : Ω → Nat → Fin s → Vec k)
    (hHatNuNonneg : ∀ ω ∈ goodInf, ∀ r w, 0 ≤ hatNu ω r w)
    (hNuClose : ∀ ω ∈ goodInf, ∀ r w, |inst.nu w - hatNu ω r w| ≤ d ω r w)
    (hUnit : ∀ w x, 0 ≤ inst.mu w x ∧ inst.mu w x ≤ 1)
    (hInfLocal :
      ∀ ω ∈ goodInf, ∀ r w x, infLower ω r w x ≤ inst.mu w x ∧ inst.mu w x ≤ infUpper ω r w x)
    (goodRec : Set Ω)
    (bestRec : Policy s k)
    (recLcb recUcb : Ω → Policy s k → Rat)
    (hRecCover : goodRec ⊆ CoverEvent (recPolicyValue inst.nu inst.g) recLcb recUcb)
    (hRecSep : goodRec ⊆ SeparationEvent recLcb recUcb bestRec)
    (goodTrt : Set Ω)
    (bestTrt : Policy s k)
    (trtLcb trtUcb : Ω → Policy s k → Rat)
    (hTrtCover : goodTrt ⊆ CoverEvent (strPolicyValue inst.nu inst.mu) trtLcb trtUcb)
    (hTrtSep : goodTrt ⊆ SeparationEvent trtLcb trtUcb bestTrt)
    (epsInf epsRec epsTrt : ENNReal)
    (hInfFail : μ goodInfᶜ ≤ epsInf)
    (hRecFail : μ goodRecᶜ ≤ epsRec)
    (hTrtFail : μ goodTrtᶜ ≤ epsTrt) :
    μ
      (ObjectiveSpecificGuaranteesEvent
        inst
        (fun ω r pi => policyLowerBound (hatNu ω r) (infLower ω r) (d ω r) pi)
        (fun ω r pi => policyUpperBound (hatNu ω r) (infUpper ω r) (d ω r) pi)
        bestRec
        bestTrt)ᶜ ≤
      epsInf + epsRec + epsTrt := by
  classical
  let EInf : Set Ω :=
    AllPhaseCoverEvent
      (strPolicyValue inst.nu inst.mu)
      (fun ω r pi => policyLowerBound (hatNu ω r) (infLower ω r) (d ω r) pi)
      (fun ω r pi => policyUpperBound (hatNu ω r) (infUpper ω r) (d ω r) pi)
  let ERec : Set Ω :=
    IdentificationEvent (recPolicyValue inst.nu inst.g) bestRec
  let ETrt : Set Ω :=
    IdentificationEvent (strPolicyValue inst.nu inst.mu) bestTrt
  have hInfEventFail : μ EInfᶜ ≤ epsInf := by
    simpa [EInf] using
      inferenceFailureProbBound
        μ inst goodInf hatNu d infLower infUpper
        hHatNuNonneg hNuClose hUnit hInfLocal
        epsInf hInfFail
  have hRecEventFail : μ ERecᶜ ≤ epsRec := by
    simpa [ERec] using
      recIdentificationFailureProbBound
        μ inst bestRec goodRec recLcb recUcb epsRec
        hRecCover hRecSep hRecFail
  have hTrtEventFail : μ ETrtᶜ ≤ epsTrt := by
    simpa [ETrt] using
      trtIdentificationFailureProbBound
        μ inst bestTrt goodTrt trtLcb trtUcb epsTrt
        hTrtCover hTrtSep hTrtFail
  have hSub :
      (ObjectiveSpecificGuaranteesEvent
        inst
        (fun ω r pi => policyLowerBound (hatNu ω r) (infLower ω r) (d ω r) pi)
        (fun ω r pi => policyUpperBound (hatNu ω r) (infUpper ω r) (d ω r) pi)
        bestRec
        bestTrt)ᶜ ⊆
        EInfᶜ ∪ (ERecᶜ ∪ ETrtᶜ) := by
    intro ω hω
    by_cases hInf : ω ∈ EInf
    · by_cases hRec : ω ∈ ERec
      · by_cases hTrt : ω ∈ ETrt
        · exfalso
          exact hω (by
            simpa [ObjectiveSpecificGuaranteesEvent, EInf, ERec, ETrt] using
              (show ω ∈ (EInf ∩ ERec) ∩ ETrt from ⟨⟨hInf, hRec⟩, hTrt⟩))
        · exact Or.inr (Or.inr hTrt)
      · exact Or.inr (Or.inl hRec)
    · exact Or.inl hInf
  calc
    μ
      (ObjectiveSpecificGuaranteesEvent
        inst
        (fun ω r pi => policyLowerBound (hatNu ω r) (infLower ω r) (d ω r) pi)
        (fun ω r pi => policyUpperBound (hatNu ω r) (infUpper ω r) (d ω r) pi)
        bestRec
        bestTrt)ᶜ ≤
        μ (EInfᶜ ∪ (ERecᶜ ∪ ETrtᶜ)) :=
      measure_mono hSub
    _ ≤ μ EInfᶜ + μ (ERecᶜ ∪ ETrtᶜ) :=
      measure_union_le _ _
    _ ≤ μ EInfᶜ + (μ ERecᶜ + μ ETrtᶜ) := by
      exact add_le_add le_rfl (measure_union_le (ERecᶜ) (ETrtᶜ))
    _ ≤ epsInf + (epsRec + epsTrt) := by
      exact add_le_add hInfEventFail (add_le_add hRecEventFail hTrtEventFail)
    _ = epsInf + epsRec + epsTrt := by rw [add_assoc]

end PaperLevelGuarantees

section SampleComplexityLayer

def phaseTime (r : Nat) : ℝ :=
  (2 : ℝ) ^ r

theorem phaseTime_pos (r : Nat) : 0 < phaseTime r := by
  unfold phaseTime
  positivity

theorem realBudget_lt_halfGap_of_invSqrtRate
    {c eta gap t A B : ℝ}
    (ht : 0 < t)
    (hgap : 0 < gap)
    (hA : 0 ≤ A)
    (hB : 0 ≤ B)
    (hc : c ≤ A / Real.sqrt t)
    (heta : eta ≤ B / Real.sqrt t)
    (hThreshold : (4 * (A + 2 * B) / gap) ^ 2 ≤ t) :
    c + 2 * eta < gap / 2 := by
  have hsqrt : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hRoot : 4 * (A + 2 * B) / gap ≤ Real.sqrt t := by
    exact (Real.le_sqrt (by positivity) (le_of_lt ht)).2 hThreshold
  have hNumer : A + 2 * B ≤ (gap * Real.sqrt t) / 4 := by
    have hMul : 4 * (A + 2 * B) ≤ gap * Real.sqrt t := by
      simpa [mul_comm, mul_left_comm, mul_assoc] using
        (div_le_iff₀ hgap).1 hRoot
    linarith
  have hBudget : (A + 2 * B) / Real.sqrt t ≤ gap / 4 := by
    exact (div_le_iff₀ hsqrt).2 (by
      simpa [div_eq_mul_inv, mul_comm, mul_left_comm, mul_assoc] using hNumer)
  have hCombine : A / Real.sqrt t + 2 * (B / Real.sqrt t) = (A + 2 * B) / Real.sqrt t := by
    field_simp [hsqrt.ne']
  calc
    c + 2 * eta ≤ A / Real.sqrt t + 2 * (B / Real.sqrt t) := by
      nlinarith [hc, heta]
    _ = (A + 2 * B) / Real.sqrt t := hCombine
    _ ≤ gap / 4 := hBudget
    _ < gap / 2 := by linarith

theorem ratBudget_lt_halfGap_of_invSqrtRate
    {c eta gap : Rat}
    {t A B : ℝ}
    (ht : 0 < t)
    (hgap : 0 < (gap : ℝ))
    (hA : 0 ≤ A)
    (hB : 0 ≤ B)
    (hc : (c : ℝ) ≤ A / Real.sqrt t)
    (heta : (eta : ℝ) ≤ B / Real.sqrt t)
    (hThreshold : (4 * (A + 2 * B) / (gap : ℝ)) ^ 2 ≤ t) :
    c + 2 * eta < gap / 2 := by
  have hReal :
      (c : ℝ) + 2 * (eta : ℝ) < (gap : ℝ) / 2 :=
    realBudget_lt_halfGap_of_invSqrtRate ht hgap hA hB hc heta hThreshold
  exact_mod_cast hReal

theorem recIdentificationOfInvSqrtRate
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Vec s)
    (lower upper : Fin s → Vec k)
    (best : Policy s k)
    {gap c eta : Rat}
    {t A B : ℝ}
    (hCover :
      ∀ pi,
        policyLowerBound hatNu lower d pi ≤ recPolicyValue inst.nu inst.g pi ∧
          recPolicyValue inst.nu inst.g pi ≤ policyUpperBound hatNu upper d pi)
    (hGap :
      ∀ pi, pi ≠ best →
        recPolicyValue inst.nu inst.g pi + gap ≤ recPolicyValue inst.nu inst.g best)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu w)
    (hMass : ∑ w : Fin s, hatNu w = 1)
    (hLocalWidth : ∀ w x, upper w x - lower w x < c)
    (hContext : contextError d ≤ eta)
    (ht : 0 < t)
    (hgap : 0 < (gap : ℝ))
    (hA : 0 ≤ A)
    (hB : 0 ≤ B)
    (hc : (c : ℝ) ≤ A / Real.sqrt t)
    (heta : (eta : ℝ) ≤ B / Real.sqrt t)
    (hThreshold : (4 * (A + 2 * B) / (gap : ℝ)) ^ 2 ≤ t) :
    ∀ pi, pi ≠ best → recPolicyValue inst.nu inst.g pi < recPolicyValue inst.nu inst.g best := by
  have hBudgetEta : c + 2 * eta < gap / 2 :=
    ratBudget_lt_halfGap_of_invSqrtRate ht hgap hA hB hc heta hThreshold
  have hBudget : c + 2 * contextError d < gap / 2 := by
    have hCtx : c + 2 * contextError d ≤ c + 2 * eta := by
      nlinarith [hContext]
    exact lt_of_le_of_lt hCtx hBudgetEta
  exact recIdentificationOfLocalWidth
    inst hatNu d lower upper best
    hCover hGap hHatNuNonneg hMass hLocalWidth hBudget

theorem trtIdentificationOfInvSqrtRate
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Vec s)
    (lower upper : Fin s → Vec k)
    (best : Policy s k)
    {gap c eta : Rat}
    {t A B : ℝ}
    (hCover :
      ∀ pi,
        policyLowerBound hatNu lower d pi ≤ strPolicyValue inst.nu inst.mu pi ∧
          strPolicyValue inst.nu inst.mu pi ≤ policyUpperBound hatNu upper d pi)
    (hGap :
      ∀ pi, pi ≠ best →
        strPolicyValue inst.nu inst.mu pi + gap ≤ strPolicyValue inst.nu inst.mu best)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu w)
    (hMass : ∑ w : Fin s, hatNu w = 1)
    (hLocalWidth : ∀ w x, upper w x - lower w x < c)
    (hContext : contextError d ≤ eta)
    (ht : 0 < t)
    (hgap : 0 < (gap : ℝ))
    (hA : 0 ≤ A)
    (hB : 0 ≤ B)
    (hc : (c : ℝ) ≤ A / Real.sqrt t)
    (heta : (eta : ℝ) ≤ B / Real.sqrt t)
    (hThreshold : (4 * (A + 2 * B) / (gap : ℝ)) ^ 2 ≤ t) :
    ∀ pi, pi ≠ best → strPolicyValue inst.nu inst.mu pi < strPolicyValue inst.nu inst.mu best := by
  have hBudgetEta : c + 2 * eta < gap / 2 :=
    ratBudget_lt_halfGap_of_invSqrtRate ht hgap hA hB hc heta hThreshold
  have hBudget : c + 2 * contextError d < gap / 2 := by
    have hCtx : c + 2 * contextError d ≤ c + 2 * eta := by
      nlinarith [hContext]
    exact lt_of_le_of_lt hCtx hBudgetEta
  exact trtIdentificationOfLocalWidth
    inst hatNu d lower upper best
    hCover hGap hHatNuNonneg hMass hLocalWidth hBudget

theorem recIdentificationAtPhaseOfInvSqrtRate
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Nat → Vec s)
    (lower upper : Nat → Fin s → Vec k)
    (best : Policy s k)
    {r : Nat}
    {gap c eta : Rat}
    {A B : ℝ}
    (hCover :
      ∀ pi,
        policyLowerBound (hatNu r) (lower r) (d r) pi ≤ recPolicyValue inst.nu inst.g pi ∧
          recPolicyValue inst.nu inst.g pi ≤ policyUpperBound (hatNu r) (upper r) (d r) pi)
    (hGap :
      ∀ pi, pi ≠ best →
        recPolicyValue inst.nu inst.g pi + gap ≤ recPolicyValue inst.nu inst.g best)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu r w)
    (hMass : ∑ w : Fin s, hatNu r w = 1)
    (hLocalWidth : ∀ w x, upper r w x - lower r w x < c)
    (hContext : contextError (d r) ≤ eta)
    (hgap : 0 < (gap : ℝ))
    (hA : 0 ≤ A)
    (hB : 0 ≤ B)
    (hc : (c : ℝ) ≤ A / Real.sqrt (phaseTime r))
    (heta : (eta : ℝ) ≤ B / Real.sqrt (phaseTime r))
    (hThreshold : (4 * (A + 2 * B) / (gap : ℝ)) ^ 2 ≤ phaseTime r) :
    ∀ pi, pi ≠ best → recPolicyValue inst.nu inst.g pi < recPolicyValue inst.nu inst.g best := by
  exact recIdentificationOfInvSqrtRate
    inst (hatNu r) (d r) (lower r) (upper r) best
    hCover hGap hHatNuNonneg hMass hLocalWidth hContext
    (phaseTime_pos r) hgap hA hB hc heta hThreshold

theorem trtIdentificationAtPhaseOfInvSqrtRate
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Nat → Vec s)
    (lower upper : Nat → Fin s → Vec k)
    (best : Policy s k)
    {r : Nat}
    {gap c eta : Rat}
    {A B : ℝ}
    (hCover :
      ∀ pi,
        policyLowerBound (hatNu r) (lower r) (d r) pi ≤ strPolicyValue inst.nu inst.mu pi ∧
          strPolicyValue inst.nu inst.mu pi ≤ policyUpperBound (hatNu r) (upper r) (d r) pi)
    (hGap :
      ∀ pi, pi ≠ best →
        strPolicyValue inst.nu inst.mu pi + gap ≤ strPolicyValue inst.nu inst.mu best)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu r w)
    (hMass : ∑ w : Fin s, hatNu r w = 1)
    (hLocalWidth : ∀ w x, upper r w x - lower r w x < c)
    (hContext : contextError (d r) ≤ eta)
    (hgap : 0 < (gap : ℝ))
    (hA : 0 ≤ A)
    (hB : 0 ≤ B)
    (hc : (c : ℝ) ≤ A / Real.sqrt (phaseTime r))
    (heta : (eta : ℝ) ≤ B / Real.sqrt (phaseTime r))
    (hThreshold : (4 * (A + 2 * B) / (gap : ℝ)) ^ 2 ≤ phaseTime r) :
    ∀ pi, pi ≠ best → strPolicyValue inst.nu inst.mu pi < strPolicyValue inst.nu inst.mu best := by
  exact trtIdentificationOfInvSqrtRate
    inst (hatNu r) (d r) (lower r) (upper r) best
    hCover hGap hHatNuNonneg hMass hLocalWidth hContext
    (phaseTime_pos r) hgap hA hB hc heta hThreshold

noncomputable def complianceRadius (logA n : ℝ) : ℝ :=
  Real.sqrt (2 * logA / n)

noncomputable def outcomeRadius (logB n : ℝ) : ℝ :=
  Real.sqrt (logB / (2 * n))

noncomputable def etaRadius (S logD t : ℝ) : ℝ :=
  S * Real.sqrt (logD / (2 * t))

noncomputable def recRateConst (K νmin logB : ℝ) : ℝ :=
  2 * Real.sqrt (K * logB / (2 * νmin))

noncomputable def ctxRateConst (S logD : ℝ) : ℝ :=
  S * Real.sqrt (logD / 2)

noncomputable def trtRateConst (L K νmin logA logB : ℝ) : ℝ :=
  4 * L * (Real.sqrt (2 * K * logA / νmin) + Real.sqrt (K * logB / (2 * νmin)))

noncomputable def contextPhaseLog (δ : ℝ) (s : Nat) (r : Nat) : ℝ :=
  Real.log (2 * (s : ℝ) / phaseFailureBudget δ r)

noncomputable def outcomePhaseLog (δ : ℝ) (s k : Nat) (r : Nat) : ℝ :=
  Real.log (2 * (s : ℝ) * (k : ℝ) / phaseFailureBudget δ r)

noncomputable def compliancePhaseLog (δ : ℝ) (s k : Nat) (r : Nat) : ℝ :=
  Real.log (((2 : ℝ) ^ k) * (s : ℝ) * (k : ℝ) / phaseFailureBudget δ r)

theorem contextPhaseLog_nonneg
    {δ : ℝ} {s r : Nat}
    (hδ : 0 < δ)
    (hδ1 : δ ≤ 1)
    (hs : 0 < s) :
    0 ≤ contextPhaseLog δ s r := by
  unfold contextPhaseLog
  apply Real.log_nonneg
  have hBudgetPos : 0 < phaseFailureBudget δ r := phaseFailureBudget_pos hδ r
  have hBudgetLe : phaseFailureBudget δ r ≤ 1 := by
    exact (phaseFailureBudget_le_self (le_of_lt hδ) r).trans hδ1
  have hs' : (1 : ℝ) ≤ 2 * (s : ℝ) := by
    have hs1 : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
    nlinarith
  exact (le_div_iff₀ hBudgetPos).2 (by simpa using le_trans hBudgetLe hs')

theorem outcomePhaseLog_nonneg
    {δ : ℝ} {s k r : Nat}
    (hδ : 0 < δ)
    (hδ1 : δ ≤ 1)
    (hs : 0 < s)
    (hk : 0 < k) :
    0 ≤ outcomePhaseLog δ s k r := by
  unfold outcomePhaseLog
  apply Real.log_nonneg
  have hBudgetPos : 0 < phaseFailureBudget δ r := phaseFailureBudget_pos hδ r
  have hBudgetLe : phaseFailureBudget δ r ≤ 1 := by
    exact (phaseFailureBudget_le_self (le_of_lt hδ) r).trans hδ1
  have hNum : (1 : ℝ) ≤ 2 * (s : ℝ) * (k : ℝ) := by
    have hs1 : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
    have hk1 : (1 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
    nlinarith
  exact (le_div_iff₀ hBudgetPos).2 (by simpa using le_trans hBudgetLe hNum)

theorem compliancePhaseLog_nonneg
    {δ : ℝ} {s k r : Nat}
    (hδ : 0 < δ)
    (hδ1 : δ ≤ 1)
    (hs : 0 < s)
    (hk : 0 < k) :
    0 ≤ compliancePhaseLog δ s k r := by
  unfold compliancePhaseLog
  apply Real.log_nonneg
  have hBudgetPos : 0 < phaseFailureBudget δ r := phaseFailureBudget_pos hδ r
  have hBudgetLe : phaseFailureBudget δ r ≤ 1 := by
    exact (phaseFailureBudget_le_self (le_of_lt hδ) r).trans hδ1
  have hPow : (1 : ℝ) ≤ (2 : ℝ) ^ k := by
    have hPowNat : 1 ≤ 2 ^ k := by
      exact Nat.one_le_pow _ _ (by decide : 0 < 2)
    exact_mod_cast hPowNat
  have hProd : (1 : ℝ) ≤ (s : ℝ) * (k : ℝ) := by
    have hs1 : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
    have hk1 : (1 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
    nlinarith
  have hMul :
      (s : ℝ) * (k : ℝ) ≤ ((2 : ℝ) ^ k) * ((s : ℝ) * (k : ℝ)) := by
    have hNonneg : 0 ≤ (s : ℝ) * (k : ℝ) := by positivity
    simpa [one_mul] using (mul_le_mul_of_nonneg_right hPow hNonneg)
  have hNum : (1 : ℝ) ≤ ((2 : ℝ) ^ k) * (s : ℝ) * (k : ℝ) := by
    calc
      (1 : ℝ) ≤ (s : ℝ) * (k : ℝ) := hProd
      _ ≤ ((2 : ℝ) ^ k) * ((s : ℝ) * (k : ℝ)) := hMul
      _ = ((2 : ℝ) ^ k) * (s : ℝ) * (k : ℝ) := by ring
  exact (le_div_iff₀ hBudgetPos).2 (by simpa using le_trans hBudgetLe hNum)

theorem outcomeRadius_le_invSqrt_of_visitLowerBound
    {logB n t νmin K : ℝ}
    (hlogB : 0 ≤ logB)
    (hn : 0 < n)
    (ht : 0 < t)
    (hν : 0 < νmin)
    (hK : 0 < K)
    (hVisit : t * νmin / K ≤ n) :
    outcomeRadius logB n ≤
      Real.sqrt (K * logB / (2 * νmin)) / Real.sqrt t := by
  have hInv :
      1 / n ≤ 1 / (t * νmin / K) := by
    exact one_div_le_one_div_of_le (by positivity : 0 < t * νmin / K) hVisit
  unfold outcomeRadius
  calc
    Real.sqrt (logB / (2 * n))
      ≤ Real.sqrt (K * logB / (2 * νmin * t)) := by
        apply Real.sqrt_le_sqrt
        calc
          logB / (2 * n) = (logB / 2) * (1 / n) := by
            field_simp [hn.ne']
          _ ≤ (logB / 2) * (1 / (t * νmin / K)) := by
            exact mul_le_mul_of_nonneg_left hInv (by positivity)
          _ = K * logB / (2 * νmin * t) := by
            field_simp [ht.ne', hν.ne', hK.ne']
    _ = Real.sqrt (K * logB / (2 * νmin)) / Real.sqrt t := by
      have hNum : 0 ≤ K * logB / (2 * νmin) := by positivity
      rw [show K * logB / (2 * νmin * t) = (K * logB / (2 * νmin)) / t by
        field_simp [ht.ne']]
      rw [Real.sqrt_div hNum]

theorem complianceRadius_le_invSqrt_of_visitLowerBound
    {logA n t νmin K : ℝ}
    (hlogA : 0 ≤ logA)
    (hn : 0 < n)
    (ht : 0 < t)
    (hν : 0 < νmin)
    (hK : 0 < K)
    (hVisit : t * νmin / K ≤ n) :
    complianceRadius logA n ≤
      Real.sqrt (2 * K * logA / νmin) / Real.sqrt t := by
  have hInv :
      1 / n ≤ 1 / (t * νmin / K) := by
    exact one_div_le_one_div_of_le (by positivity : 0 < t * νmin / K) hVisit
  unfold complianceRadius
  calc
    Real.sqrt (2 * logA / n)
      ≤ Real.sqrt (2 * K * logA / (νmin * t)) := by
        apply Real.sqrt_le_sqrt
        calc
          2 * logA / n = (2 * logA) * (1 / n) := by
            field_simp [hn.ne']
          _ ≤ (2 * logA) * (1 / (t * νmin / K)) := by
            exact mul_le_mul_of_nonneg_left hInv (by positivity)
          _ = 2 * K * logA / (νmin * t) := by
            field_simp [ht.ne', hν.ne', hK.ne']
    _ = Real.sqrt (2 * K * logA / νmin) / Real.sqrt t := by
      have hNum : 0 ≤ 2 * K * logA / νmin := by positivity
      rw [show 2 * K * logA / (νmin * t) = (2 * K * logA / νmin) / t by
        field_simp [ht.ne']]
      rw [Real.sqrt_div hNum]

theorem etaRadius_eq_invSqrt
    {S logD t : ℝ}
    (hlogD : 0 ≤ logD)
    (ht : 0 < t) :
    etaRadius S logD t = ctxRateConst S logD / Real.sqrt t := by
  unfold etaRadius ctxRateConst
  have hNum : 0 ≤ logD / 2 := by positivity
  rw [show logD / (2 * t) = (logD / 2) / t by
    field_simp [ht.ne']]
  rw [Real.sqrt_div hNum]
  rw [mul_div_assoc]

theorem recIdentificationAtPhaseOfPaperRate
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Nat → Vec s)
    (lower upper : Nat → Fin s → Vec k)
    (best : Policy s k)
    {r : Nat}
    {gap c eta : Rat}
    {n νmin K S logB logD : ℝ}
    (hCover :
      ∀ pi,
        policyLowerBound (hatNu r) (lower r) (d r) pi ≤ recPolicyValue inst.nu inst.g pi ∧
          recPolicyValue inst.nu inst.g pi ≤ policyUpperBound (hatNu r) (upper r) (d r) pi)
    (hGap :
      ∀ pi, pi ≠ best →
        recPolicyValue inst.nu inst.g pi + gap ≤ recPolicyValue inst.nu inst.g best)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu r w)
    (hMass : ∑ w : Fin s, hatNu r w = 1)
    (hLocalWidth : ∀ w x, upper r w x - lower r w x < c)
    (hContext : contextError (d r) ≤ eta)
    (hgap : 0 < (gap : ℝ))
    (hν : 0 < νmin)
    (hK : 0 < K)
    (hS : 0 ≤ S)
    (hlogB : 0 ≤ logB)
    (hlogD : 0 ≤ logD)
    (hcRadius : (c : ℝ) ≤ 2 * outcomeRadius logB n)
    (hetaRadius : (eta : ℝ) ≤ etaRadius S logD (phaseTime r))
    (hVisit : phaseTime r * νmin / K ≤ n)
    (hThreshold :
      (4 * (recRateConst K νmin logB + 2 * ctxRateConst S logD) / (gap : ℝ)) ^ 2 ≤ phaseTime r) :
    ∀ pi, pi ≠ best → recPolicyValue inst.nu inst.g pi < recPolicyValue inst.nu inst.g best := by
  have hn : 0 < n := by
    have : 0 < phaseTime r * νmin / K := by
      exact div_pos (mul_pos (phaseTime_pos r) hν) hK
    exact lt_of_lt_of_le this hVisit
  have hc :
      (c : ℝ) ≤ recRateConst K νmin logB / Real.sqrt (phaseTime r) := by
    calc
      (c : ℝ) ≤ 2 * outcomeRadius logB n := hcRadius
      _ ≤ 2 * (Real.sqrt (K * logB / (2 * νmin)) / Real.sqrt (phaseTime r)) := by
        gcongr
        exact outcomeRadius_le_invSqrt_of_visitLowerBound
          hlogB hn
          (phaseTime_pos r) hν hK hVisit
      _ = recRateConst K νmin logB / Real.sqrt (phaseTime r) := by
        unfold recRateConst
        ring
  have heta :
      (eta : ℝ) ≤ ctxRateConst S logD / Real.sqrt (phaseTime r) := by
    calc
      (eta : ℝ) ≤ etaRadius S logD (phaseTime r) := hetaRadius
      _ = ctxRateConst S logD / Real.sqrt (phaseTime r) :=
        etaRadius_eq_invSqrt hlogD (phaseTime_pos r)
  exact recIdentificationAtPhaseOfInvSqrtRate
    inst hatNu d lower upper best
    hCover hGap hHatNuNonneg hMass hLocalWidth hContext
    hgap
    (by
      unfold recRateConst
      positivity)
    (by
      unfold ctxRateConst
      positivity)
    hc heta hThreshold

theorem trtIdentificationAtPhaseOfPaperRate
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Nat → Vec s)
    (lower upper : Nat → Fin s → Vec k)
    (best : Policy s k)
    {r : Nat}
    {gap c eta : Rat}
    {n νmin K L logA logB S logD : ℝ}
    (hCover :
      ∀ pi,
        policyLowerBound (hatNu r) (lower r) (d r) pi ≤ strPolicyValue inst.nu inst.mu pi ∧
          strPolicyValue inst.nu inst.mu pi ≤ policyUpperBound (hatNu r) (upper r) (d r) pi)
    (hGap :
      ∀ pi, pi ≠ best →
        strPolicyValue inst.nu inst.mu pi + gap ≤ strPolicyValue inst.nu inst.mu best)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu r w)
    (hMass : ∑ w : Fin s, hatNu r w = 1)
    (hLocalWidth : ∀ w x, upper r w x - lower r w x < c)
    (hContext : contextError (d r) ≤ eta)
    (hgap : 0 < (gap : ℝ))
    (hν : 0 < νmin)
    (hK : 0 < K)
    (hL : 0 ≤ L)
    (hS : 0 ≤ S)
    (hlogA : 0 ≤ logA)
    (hlogB : 0 ≤ logB)
    (hlogD : 0 ≤ logD)
    (hcRadius : (c : ℝ) ≤ 4 * L * (complianceRadius logA n + outcomeRadius logB n))
    (hetaRadius : (eta : ℝ) ≤ etaRadius S logD (phaseTime r))
    (hVisit : phaseTime r * νmin / K ≤ n)
    (hThreshold :
      (4 * (trtRateConst L K νmin logA logB + 2 * ctxRateConst S logD) / (gap : ℝ)) ^ 2 ≤
        phaseTime r) :
    ∀ pi, pi ≠ best → strPolicyValue inst.nu inst.mu pi < strPolicyValue inst.nu inst.mu best := by
  have hn : 0 < n := by
    have : 0 < phaseTime r * νmin / K := by
      exact div_pos (mul_pos (phaseTime_pos r) hν) hK
    exact lt_of_lt_of_le this hVisit
  have hComp :
      complianceRadius logA n ≤
        Real.sqrt (2 * K * logA / νmin) / Real.sqrt (phaseTime r) :=
    complianceRadius_le_invSqrt_of_visitLowerBound
      hlogA hn
      (phaseTime_pos r) hν hK hVisit
  have hOut :
      outcomeRadius logB n ≤
        Real.sqrt (K * logB / (2 * νmin)) / Real.sqrt (phaseTime r) :=
    outcomeRadius_le_invSqrt_of_visitLowerBound
      hlogB hn
      (phaseTime_pos r) hν hK hVisit
  have hc :
      (c : ℝ) ≤ trtRateConst L K νmin logA logB / Real.sqrt (phaseTime r) := by
    calc
      (c : ℝ) ≤ 4 * L * (complianceRadius logA n + outcomeRadius logB n) := hcRadius
      _ ≤ 4 * L *
            (Real.sqrt (2 * K * logA / νmin) / Real.sqrt (phaseTime r) +
              Real.sqrt (K * logB / (2 * νmin)) / Real.sqrt (phaseTime r)) := by
        gcongr
      _ = trtRateConst L K νmin logA logB / Real.sqrt (phaseTime r) := by
        unfold trtRateConst
        field_simp [Real.sqrt_ne_zero'.2 (phaseTime_pos r)]
  have heta :
      (eta : ℝ) ≤ ctxRateConst S logD / Real.sqrt (phaseTime r) := by
    calc
      (eta : ℝ) ≤ etaRadius S logD (phaseTime r) := hetaRadius
      _ = ctxRateConst S logD / Real.sqrt (phaseTime r) :=
        etaRadius_eq_invSqrt hlogD (phaseTime_pos r)
  exact trtIdentificationAtPhaseOfInvSqrtRate
    inst hatNu d lower upper best
    hCover hGap hHatNuNonneg hMass hLocalWidth hContext
    hgap
    (by
      unfold trtRateConst
      positivity)
    (by
      unfold ctxRateConst
      positivity)
    hc heta hThreshold

theorem recIdentificationAtPhaseOfExactSplitRate
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Nat → Vec s)
    (lower upper : Nat → Fin s → Vec k)
    (best : Policy s k)
    {r : Nat}
    {gap c eta : Rat}
    {n νmin δ : ℝ}
    (hCover :
      ∀ pi,
        policyLowerBound (hatNu r) (lower r) (d r) pi ≤ recPolicyValue inst.nu inst.g pi ∧
          recPolicyValue inst.nu inst.g pi ≤ policyUpperBound (hatNu r) (upper r) (d r) pi)
    (hGap :
      ∀ pi, pi ≠ best →
        recPolicyValue inst.nu inst.g pi + gap ≤ recPolicyValue inst.nu inst.g best)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu r w)
    (hMass : ∑ w : Fin s, hatNu r w = 1)
    (hLocalWidth : ∀ w x, upper r w x - lower r w x < c)
    (hContext : contextError (d r) ≤ eta)
    (hs : 0 < s)
    (hk : 0 < k)
    (hδ : 0 < δ)
    (hδ1 : δ ≤ 1)
    (hgap : 0 < (gap : ℝ))
    (hν : 0 < νmin)
    (hcRadius : (c : ℝ) ≤ 2 * outcomeRadius (outcomePhaseLog δ s k r) n)
    (hetaRadius : (eta : ℝ) ≤ etaRadius (s : ℝ) (contextPhaseLog δ s r) (phaseTime r))
    (hVisit : phaseTime r * νmin / (k : ℝ) ≤ n)
    (hThreshold :
      (4 *
          (recRateConst (k : ℝ) νmin (outcomePhaseLog δ s k r) +
            2 * ctxRateConst (s : ℝ) (contextPhaseLog δ s r)) /
          (gap : ℝ)) ^ 2 ≤
        phaseTime r) :
    ∀ pi, pi ≠ best → recPolicyValue inst.nu inst.g pi < recPolicyValue inst.nu inst.g best := by
  exact recIdentificationAtPhaseOfPaperRate
    (K := (k : ℝ))
    (S := (s : ℝ))
    (logB := outcomePhaseLog δ s k r)
    (logD := contextPhaseLog δ s r)
    inst hatNu d lower upper best
    hCover hGap hHatNuNonneg hMass hLocalWidth hContext
    hgap
    hν
    (by exact_mod_cast hk)
    (by positivity)
    (outcomePhaseLog_nonneg hδ hδ1 hs hk)
    (contextPhaseLog_nonneg hδ hδ1 hs)
    hcRadius hetaRadius hVisit hThreshold

theorem trtIdentificationAtPhaseOfExactSplitRate
    {s k : Nat}
    (inst : FiniteContextInstance s k)
    (hatNu d : Nat → Vec s)
    (lower upper : Nat → Fin s → Vec k)
    (best : Policy s k)
    {r : Nat}
    {gap c eta : Rat}
    {n νmin L δ : ℝ}
    (hCover :
      ∀ pi,
        policyLowerBound (hatNu r) (lower r) (d r) pi ≤ strPolicyValue inst.nu inst.mu pi ∧
          strPolicyValue inst.nu inst.mu pi ≤ policyUpperBound (hatNu r) (upper r) (d r) pi)
    (hGap :
      ∀ pi, pi ≠ best →
        strPolicyValue inst.nu inst.mu pi + gap ≤ strPolicyValue inst.nu inst.mu best)
    (hHatNuNonneg : ∀ w, 0 ≤ hatNu r w)
    (hMass : ∑ w : Fin s, hatNu r w = 1)
    (hLocalWidth : ∀ w x, upper r w x - lower r w x < c)
    (hContext : contextError (d r) ≤ eta)
    (hs : 0 < s)
    (hk : 0 < k)
    (hδ : 0 < δ)
    (hδ1 : δ ≤ 1)
    (hgap : 0 < (gap : ℝ))
    (hν : 0 < νmin)
    (hL : 0 ≤ L)
    (hcRadius :
      (c : ℝ) ≤
        4 * L *
          (complianceRadius (compliancePhaseLog δ s k r) n +
            outcomeRadius (outcomePhaseLog δ s k r) n))
    (hetaRadius : (eta : ℝ) ≤ etaRadius (s : ℝ) (contextPhaseLog δ s r) (phaseTime r))
    (hVisit : phaseTime r * νmin / (k : ℝ) ≤ n)
    (hThreshold :
      (4 *
          (trtRateConst L (k : ℝ) νmin (compliancePhaseLog δ s k r) (outcomePhaseLog δ s k r) +
            2 * ctxRateConst (s : ℝ) (contextPhaseLog δ s r)) /
          (gap : ℝ)) ^ 2 ≤
        phaseTime r) :
    ∀ pi, pi ≠ best → strPolicyValue inst.nu inst.mu pi < strPolicyValue inst.nu inst.mu best := by
  exact trtIdentificationAtPhaseOfPaperRate
    (K := (k : ℝ))
    (L := L)
    (S := (s : ℝ))
    (logA := compliancePhaseLog δ s k r)
    (logB := outcomePhaseLog δ s k r)
    (logD := contextPhaseLog δ s r)
    inst hatNu d lower upper best
    hCover hGap hHatNuNonneg hMass hLocalWidth hContext
    hgap
    hν
    (by exact_mod_cast hk)
    hL
    (by positivity)
    (compliancePhaseLog_nonneg hδ hδ1 hs hk)
    (outcomePhaseLog_nonneg hδ hδ1 hs hk)
    (contextPhaseLog_nonneg hδ hδ1 hs)
    hcRadius hetaRadius hVisit hThreshold

end SampleComplexityLayer

section SequentialMartingaleLayer

open MeasureTheory ProbabilityTheory

def CrossingEvent {Ω : Type} (f : ℕ → Ω → ℝ) (a : ℝ) (n : ℕ) : Set Ω :=
  {ω | ∃ k ∈ Set.Icc 0 n, a ≤ f k ω}

def AnytimeCrossingEvent {Ω : Type} (f : ℕ → Ω → ℝ) (a : ℝ) : Set Ω :=
  {ω | ∃ n, a ≤ f n ω}

theorem stoppedValue_neg
    {Ω : Type} {f : ℕ → Ω → ℝ} {τ : Ω → ℕ∞} :
    stoppedValue (-f) τ = fun ω => -stoppedValue f τ ω := by
  funext ω
  simp [stoppedValue]

theorem Supermartingale.expected_stoppedValue_antitone
    {Ω : Type} {m0 : MeasurableSpace Ω}
    {μ : Measure Ω} {𝒢 : Filtration ℕ m0}
    {f : ℕ → Ω → ℝ} {τ π : Ω → ℕ∞}
    [SigmaFiniteFiltration μ 𝒢]
    (hf : Supermartingale f 𝒢 μ)
    (hτ : IsStoppingTime 𝒢 τ)
    (hπ : IsStoppingTime 𝒢 π)
    (hle : τ ≤ π)
    {N : ℕ}
    (hbdd : ∀ ω, π ω ≤ N) :
    μ[stoppedValue f π] ≤ μ[stoppedValue f τ] := by
  have hNeg :=
    hf.neg.expected_stoppedValue_mono hτ hπ hle hbdd
  have hτneg : μ[stoppedValue (-f) τ] = -μ[stoppedValue f τ] := by
    rw [stoppedValue_neg, integral_neg]
  have hπneg : μ[stoppedValue (-f) π] = -μ[stoppedValue f π] := by
    rw [stoppedValue_neg, integral_neg]
  linarith

theorem crossingEvent_subset_stoppedValue_levelSet
    {Ω : Type} {f : ℕ → Ω → ℝ} {a : ℝ} {n : ℕ} :
    CrossingEvent f a n ⊆
      {ω | a ≤ stoppedValue f (fun ω ↦ ((hittingBtwn f {y : ℝ | a ≤ y} 0 n ω : ℕ) : ℕ∞)) ω} := by
  intro ω hω
  simpa [CrossingEvent] using
    (stoppedValue_hittingBtwn_mem
      (u := f) (s := {y : ℝ | a ≤ y}) (n := 0) (m := n) hω)

theorem monotone_crossingEvent
    {Ω : Type} {f : ℕ → Ω → ℝ} {a : ℝ} :
    Monotone (CrossingEvent f a) := by
  intro n m hnm ω hω
  rcases hω with ⟨k, hk, hkLevel⟩
  exact ⟨k, ⟨hk.1, hk.2.trans hnm⟩, hkLevel⟩

theorem anytimeCrossingEvent_eq_iUnion
    {Ω : Type} {f : ℕ → Ω → ℝ} {a : ℝ} :
    AnytimeCrossingEvent f a = ⋃ n, CrossingEvent f a n := by
  ext ω
  constructor
  · rintro ⟨n, hn⟩
    refine Set.mem_iUnion.2 ⟨n, ?_⟩
    exact ⟨n, by simp, hn⟩
  · intro hω
    rcases Set.mem_iUnion.1 hω with ⟨n, hωn⟩
    rcases hωn with ⟨k, _, hkLevel⟩
    exact ⟨k, hkLevel⟩

theorem measure_crossingEvent_le_div_of_nonneg_supermartingale
    {Ω : Type} {m0 : MeasurableSpace Ω}
    {μ : Measure Ω} [IsFiniteMeasure μ]
    {𝒢 : Filtration ℕ m0}
    {f : ℕ → Ω → ℝ}
    [SigmaFiniteFiltration μ 𝒢]
    (hf : Supermartingale f 𝒢 μ)
    (hnonneg : ∀ i ω, 0 ≤ f i ω)
    {a : ℝ} (ha : 0 < a)
    (n : ℕ) :
    μ.real (CrossingEvent f a n) ≤ μ[f 0] / a := by
  let τ : Ω → ℕ∞ := fun ω ↦ ((hittingBtwn f {y : ℝ | a ≤ y} 0 n ω : ℕ) : ℕ∞)
  have hτ : IsStoppingTime 𝒢 τ := by
    simpa [τ] using
      (hittingBtwn_isStoppingTime
        (f := 𝒢) (u := f) (s := {y : ℝ | a ≤ y}) (n := 0) (n' := n)
        hf.stronglyAdapted measurableSet_Ici)
  have hτle : ∀ ω, τ ω ≤ n := by
    intro ω
    change (((hittingBtwn f {y : ℝ | a ≤ y} 0 n ω : ℕ) : ℕ∞) ≤ n)
    exact_mod_cast hittingBtwn_le (u := f) (s := {y : ℝ | a ≤ y}) (n := 0) (m := n) ω
  have h0leτ : (fun _ ↦ (0 : ℕ∞)) ≤ τ := by
    intro ω
    change (0 : ℕ∞) ≤ ((hittingBtwn f {y : ℝ | a ≤ y} 0 n ω : ℕ) : ℕ∞)
    exact_mod_cast le_hittingBtwn (u := f) (s := {y : ℝ | a ≤ y}) (n := 0) (m := n)
      (Nat.zero_le n) ω
  have hStopLe : μ[stoppedValue f τ] ≤ μ[f 0] := by
    simpa [stoppedValue_const] using
      (Supermartingale.expected_stoppedValue_antitone
        (μ := μ) (𝒢 := 𝒢) (f := f) hf
        (hτ := isStoppingTime_const _ 0) hτ h0leτ hτle)
  have hStopInt : Integrable (stoppedValue f τ) μ := by
    have hNegInt : Integrable (fun ω ↦ -stoppedValue (-f) τ ω) μ :=
      (hf.neg.integrable_stoppedValue hτ hτle).neg
    refine Integrable.congr hNegInt (Filter.Eventually.of_forall ?_)
    intro ω
    simp [stoppedValue_neg]
  have hStopNonneg : 0 ≤ᵐ[μ] stoppedValue f τ := by
    filter_upwards with ω
    exact hnonneg ((τ ω).untopA) ω
  have hMarkov :
      a * μ.real {ω | a ≤ stoppedValue f τ ω} ≤ μ[stoppedValue f τ] := by
    exact mul_meas_ge_le_integral_of_nonneg hStopNonneg hStopInt a
  have hLevel :
      μ.real {ω | a ≤ stoppedValue f τ ω} ≤ μ[stoppedValue f τ] / a := by
    exact (le_div_iff₀ ha).2 (by simpa [mul_comm] using hMarkov)
  calc
    μ.real (CrossingEvent f a n) ≤
        μ.real {ω | a ≤ stoppedValue f τ ω} :=
      MeasureTheory.measureReal_mono crossingEvent_subset_stoppedValue_levelSet
    _ ≤ μ[stoppedValue f τ] / a := hLevel
    _ ≤ μ[f 0] / a := by
      exact div_le_div_of_nonneg_right hStopLe ha.le

theorem measure_anytimeCrossingEvent_le_div_of_nonneg_supermartingale
    {Ω : Type} {m0 : MeasurableSpace Ω}
    {μ : Measure Ω} [IsFiniteMeasure μ]
    {𝒢 : Filtration ℕ m0}
    {f : ℕ → Ω → ℝ}
    [SigmaFiniteFiltration μ 𝒢]
    (hf : Supermartingale f 𝒢 μ)
    (hnonneg : ∀ i ω, 0 ≤ f i ω)
    {a : ℝ} (ha : 0 < a) :
    μ.real (AnytimeCrossingEvent f a) ≤ μ[f 0] / a := by
  have hInitNonneg : 0 ≤ μ[f 0] := by
    exact integral_nonneg (fun ω ↦ hnonneg 0 ω)
  have hBoundNonneg : 0 ≤ μ[f 0] / a := by
    exact div_nonneg hInitNonneg ha.le
  have hMeasure :
      μ (AnytimeCrossingEvent f a) ≤ ENNReal.ofReal (μ[f 0] / a) := by
    rw [anytimeCrossingEvent_eq_iUnion, monotone_crossingEvent.measure_iUnion]
    refine iSup_le ?_
    intro n
    rw [← MeasureTheory.ofReal_measureReal (μ := μ) (s := CrossingEvent f a n)]
    exact ENNReal.ofReal_le_ofReal
      (measure_crossingEvent_le_div_of_nonneg_supermartingale
        (μ := μ) (𝒢 := 𝒢) (f := f) hf hnonneg ha n)
  simpa [Measure.real] using ENNReal.toReal_le_of_le_ofReal hBoundNonneg hMeasure

theorem measure_anytimeCrossingEvent_inv_le_of_unit_start
    {Ω : Type} {m0 : MeasurableSpace Ω}
    {μ : Measure Ω} [IsFiniteMeasure μ]
    {𝒢 : Filtration ℕ m0}
    {f : ℕ → Ω → ℝ}
    [SigmaFiniteFiltration μ 𝒢]
    (hf : Supermartingale f 𝒢 μ)
    (hnonneg : ∀ i ω, 0 ≤ f i ω)
    {δ : ℝ} (hδ : 0 < δ)
    (hinit : μ[f 0] ≤ 1) :
    μ.real (AnytimeCrossingEvent f (1 / δ)) ≤ δ := by
  have hVille :=
    measure_anytimeCrossingEvent_le_div_of_nonneg_supermartingale
      (μ := μ) (𝒢 := 𝒢) (f := f) hf hnonneg (by positivity : 0 < 1 / δ)
  calc
    μ.real (AnytimeCrossingEvent f (1 / δ)) ≤ μ[f 0] / (1 / δ) := hVille
    _ ≤ 1 / (1 / δ) := by
      exact div_le_div_of_nonneg_right hinit (by positivity : 0 ≤ 1 / δ)
    _ = δ := by
      field_simp [hδ.ne']

end SequentialMartingaleLayer

end OfCivicFormal
