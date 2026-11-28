import Model

namespace Mars

theorem select_total {Image : Type} (c : Image → Option InputType)
    (t : Option Table) (md : Option Mode) (x : Image) (m : Option Profile)
    (b : Budget) (l : Measurements) :
    (∃ d, Select c t md x m b l = .ok d) ∨
    (∃ e, Select c t md x m b l = .error e) := by
  cases h : Select c t md x m b l with
  | ok d => exact Or.inl ⟨d, rfl⟩
  | error e => exact Or.inr ⟨e, rfl⟩

theorem select_unique {Image : Type} (c : Image → Option InputType)
    (t : Option Table) (md : Option Mode) (x : Image) (m : Option Profile)
    (b : Budget) (l : Measurements) (u v : Result)
    (hu : Select c t md x m b l = u) (hv : Select c t md x m b l = v) : u = v :=
  hu.symm.trans hv

theorem select_valid {Image : Type} (c : Image → Option InputType)
    (t : Table) (md : Mode) (x : Image) (a : InputType) (m : Profile)
    (r : Route) (b : Budget) (l : Measurements)
    (hc : c x = some a) (ht : tableComplete t = true) (hr : t a m = some r) :
    Select c (some t) (some md) x (some m) b l = selectRoute md r b l := by
  simp [Select, hc, ht, hr, bind, Except.bind]

theorem assigned_no_costs (r : Route) :
    selectRoute .assigned r .absent .absent = .ok r := rfl

theorem assigned_budget_without_costs (r : Route) (b : Nat) :
    selectRoute .assigned r (.value b) .absent = .error .invalidBudget := rfl

theorem assigned_missing_cost (r : Route) (b : Budget) (l : Route → Option Nat)
    (h : l r = none) :
    selectRoute .assigned r b (.values l) = .error .invalidBudget := by
  cases b <;> simp [selectRoute, h]

theorem invalid_measurements (md : Mode) (r : Route) (b : Budget) :
    selectRoute md r b .invalid = .error .invalidBudget := by
  cases b <;> rfl

theorem invalid_budget (md : Mode) (r : Route) (l : Measurements) :
    selectRoute md r .invalid l = .error .invalidBudget := by
  cases l <;> rfl

theorem assigned_exact (r : Route) (cost : Costs) (budget : Option Nat) :
    assigned r cost budget = .ok r ↔ allowed budget (cost r) := by
  simp [assigned]

theorem assigned_infeasible (r : Route) (cost : Costs) (budget : Option Nat) :
    assigned r cost budget = .error .infeasible ↔ ¬ allowed budget (cost r) := by
  simp [assigned]

theorem assigned_only_cell (r : Route) (c d : Costs) (budget : Option Nat)
    (h : c r = d r) : assigned r c budget = assigned r d budget := by
  simp [assigned, h]

theorem assigned_monotone (r : Route) (cost : Costs) (b₁ b₂ : Nat)
    (hb : b₁ ≤ b₂) (h : assigned r cost (some b₁) = .ok r) :
    assigned r cost (some b₂) = .ok r := by
  simp only [assigned_exact, allowed] at *
  omega

theorem assigned_interval (r : Route) (cost : Costs) (b : Nat) :
    assigned r cost (some b) = .ok r ↔ cost r ≤ b := assigned_exact r cost (some b)

theorem assigned_valid_profile (r : Route) (l : Route → Option Nat) (c : Nat)
    (h : l r = some c) (budget : Option Nat) :
    selectRoute .assigned r (budget.elim Budget.absent Budget.value) (.values l) =
      (if allowed budget c then .ok r else .error .infeasible) := by
  cases budget <;> simp [selectRoute, h, allowed]

theorem key_lex (cost : Costs) (a b : Route) :
    key cost a ≤ key cost b ↔
    cost a < cost b ∨ (cost a = cost b ∧ a.val ≤ b.val) := by
  have ha := a.isLt
  have hb := b.isLt
  simp only [key]
  omega

theorem key_cost_le (cost : Costs) (a b : Route) (h : key cost a ≤ key cost b) :
    cost a ≤ cost b := by
  have := (key_lex cost a b).mp h
  omega

theorem key_injective (cost : Costs) (a b : Route) (h : key cost a = key cost b) :
    a = b := by
  have ha := a.isLt
  have hb := b.isLt
  apply Fin.ext
  simp only [key] at h
  omega

theorem best_none (cost : Costs) (xs : List Route) : best cost xs = none ↔ xs = [] := by
  cases xs with
  | nil => simp [best]
  | cons x xs =>
    cases h : best cost xs <;> simp [best, h]
    split <;> simp_all

theorem best_spec (cost : Costs) (xs : List Route) (d : Route)
    (h : best cost xs = some d) :
    d ∈ xs ∧ ∀ e ∈ xs, key cost d ≤ key cost e := by
  induction xs generalizing d with
  | nil => simp [best] at h
  | cons r rs ih =>
    cases hs : best cost rs with
    | none =>
      have hrs := (best_none cost rs).mp hs
      subst rs
      simp [best] at h
      subst d
      simp
    | some s =>
      obtain ⟨hmem, hmin⟩ := ih s hs
      simp only [best, hs] at h
      split at h
      · rename_i hr
        cases h
        constructor
        · simp
        · intro e he
          rcases List.mem_cons.mp he with he | he
          · subst e; exact Nat.le_refl _
          · exact Nat.le_trans hr (hmin e he)
      · rename_i hr
        cases h
        constructor
        · exact List.mem_cons_of_mem r hmem
        · intro e he
          rcases List.mem_cons.mp he with he | he
          · subst e; omega
          · exact hmin e he

theorem covers_refl (r : Route) : covers r r = true := by
  simp [covers, List.all_eq_true]

theorem covers_trans (a b c : Route)
    (hab : covers a b = true) (hbc : covers b c = true) : covers a c = true := by
  simp only [covers, List.all_eq_true, List.contains_iff_mem] at *
  intro x hx
  exact hab x (hbc x hx)

theorem candidate_self (r : Route) : r ∈ candidates r := by
  apply List.mem_filter.mpr
  refine ⟨?_, covers_refl r⟩
  change r ∈ List.ofFn (fun i : Fin 8 => i)
  exact List.mem_ofFn.mpr ⟨r, rfl⟩

theorem covering_best_exists (r : Route) (cost : Costs) :
    ∃ d, best cost (candidates r) = some d := by
  cases h : best cost (candidates r) with
  | some d => exact ⟨d, rfl⟩
  | none =>
    have hn := (best_none cost (candidates r)).mp h
    have hm := candidate_self r
    rw [hn] at hm
    simp at hm

theorem covering_no_costs (r : Route) :
    selectRoute .covering r .absent .absent = .ok r := rfl

theorem covering_budget_without_costs (r : Route) (b : Nat) :
    selectRoute .covering r (.value b) .absent = .error .invalidBudget := rfl

theorem covering_requires_all (r : Route) (b : Budget) (l : Route → Option Nat)
    (h : routes.all (fun d => (l d).isSome) = false) :
    selectRoute .covering r b (.values l) = .error .invalidBudget := by
  cases b <;> simp [selectRoute, h]

theorem covering_valid_profile (r : Route) (cost : Costs) (budget : Option Nat) :
    selectRoute .covering r (budget.elim Budget.absent Budget.value)
      (.values (fun d => some (cost d))) = covering r cost budget := by
  cases budget <;> simp [selectRoute]

theorem covering_minimum (r : Route) (cost : Costs) (budget : Option Nat) (d : Route)
    (h : covering r cost budget = .ok d) :
    d ∈ candidates r ∧ allowed budget (cost d) ∧
    ∀ e ∈ candidates r, key cost d ≤ key cost e := by
  obtain ⟨s, hs⟩ := covering_best_exists r cost
  simp only [covering, hs] at h
  split at h
  · rename_i ha
    cases h
    obtain ⟨hm, hn⟩ := best_spec cost _ d hs
    exact ⟨hm, ha, hn⟩
  · contradiction

theorem covering_exact (r : Route) (cost : Costs) (budget : Option Nat) (d : Route) :
    covering r cost budget = .ok d ↔
    d ∈ candidates r ∧ allowed budget (cost d) ∧
    ∀ e ∈ candidates r, key cost d ≤ key cost e := by
  constructor
  · exact covering_minimum r cost budget d
  · rintro ⟨hm, ha, hn⟩
    obtain ⟨s, hs⟩ := covering_best_exists r cost
    obtain ⟨hsm, hsn⟩ := best_spec cost _ s hs
    have heq : key cost s = key cost d := Nat.le_antisymm (hsn d hm) (hn s hsm)
    have he := key_injective cost s d heq
    subst s
    simp [covering, hs, ha]

theorem allowed_of_le (budget : Option Nat) (a b : Nat)
    (hle : a ≤ b) (hb : allowed budget b) : allowed budget a := by
  cases budget with
  | none => trivial
  | some n => simp only [allowed] at *; omega

theorem covering_feasible_minimum (r : Route) (cost : Costs)
    (budget : Option Nat) (d : Route) :
    covering r cost budget = .ok d ↔
    d ∈ candidates r ∧ allowed budget (cost d) ∧
    ∀ e ∈ candidates r, allowed budget (cost e) → key cost d ≤ key cost e := by
  constructor
  · intro h
    obtain ⟨hm, ha, hn⟩ := (covering_exact r cost budget d).mp h
    exact ⟨hm, ha, fun e he _ => hn e he⟩
  · rintro ⟨hm, ha, hn⟩
    obtain ⟨s, hs⟩ := covering_best_exists r cost
    obtain ⟨hsm, hsn⟩ := best_spec cost _ s hs
    have hle := hsn d hm
    have hsa := allowed_of_le budget _ _ (key_cost_le cost s d hle) ha
    have he := key_injective cost s d (Nat.le_antisymm hle (hn s hsm hsa))
    subst s
    simp [covering, hs, ha]

theorem covering_minimum_unique (r : Route) (cost : Costs)
    (budget : Option Nat) (d e : Route)
    (hd : d ∈ candidates r ∧ allowed budget (cost d) ∧
      ∀ s ∈ candidates r, allowed budget (cost s) → key cost d ≤ key cost s)
    (he : e ∈ candidates r ∧ allowed budget (cost e) ∧
      ∀ s ∈ candidates r, allowed budget (cost s) → key cost e ≤ key cost s) : d = e := by
  exact key_injective cost d e
    (Nat.le_antisymm (hd.2.2 e he.1 he.2.1) (he.2.2 d hd.1 hd.2.1))

theorem covering_infeasible (r : Route) (cost : Costs) (budget : Option Nat) :
    covering r cost budget = .error .infeasible ↔
    ∀ e ∈ candidates r, ¬ allowed budget (cost e) := by
  obtain ⟨d, hd⟩ := covering_best_exists r cost
  obtain ⟨hm, hn⟩ := best_spec cost _ d hd
  simp only [covering, hd]
  constructor
  · intro h e he ha
    have hdna : ¬ allowed budget (cost d) := by
      intro had
      simp [had] at h
    have hle := key_cost_le cost d e (hn e he)
    cases budget with
    | none => exact hdna True.intro
    | some b => simp only [allowed] at *; omega
  · intro h
    simp [h d hm]

theorem covering_budget_independent (r : Route) (cost : Costs)
    (b₁ b₂ : Option Nat) (d : Route)
    (h₁ : covering r cost b₁ = .ok d) (h₂ : allowed b₂ (cost d)) :
    covering r cost b₂ = .ok d := by
  obtain ⟨hm, _, hn⟩ := (covering_exact r cost b₁ d).mp h₁
  exact (covering_exact r cost b₂ d).mpr ⟨hm, h₂, hn⟩

theorem covering_idempotent (r : Route) (cost : Costs) (budget : Option Nat) (d : Route)
    (h : covering r cost budget = .ok d) : covering d cost budget = .ok d := by
  obtain ⟨hm, ha, hn⟩ := (covering_exact r cost budget d).mp h
  apply (covering_exact d cost budget d).mpr
  refine ⟨candidate_self d, ha, ?_⟩
  intro e he
  apply hn e
  simp only [candidates, List.mem_filter] at hm he ⊢
  exact ⟨he.1, covers_trans e d r he.2 hm.2⟩

/-- Number of entries visited by the structural minimum scan. -/
def visits : List Route → Nat
  | [] => 0
  | _ :: xs => 1 + visits xs

theorem visits_length (xs : List Route) : visits xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [visits, ih, Nat.add_comm]

theorem covering_at_most_eight (r : Route) : visits (candidates r) ≤ 8 := by
  rw [visits_length]
  exact Nat.le_trans (List.length_filter_le _ _) (by decide)

/-- The same minimum scan, instrumented with one visit per input entry. -/
def measuredBest (cost : Costs) : List Route → Option Route × Nat
  | [] => (none, 0)
  | r :: rs =>
    let tail := measuredBest cost rs
    let answer := match tail.1 with
      | none => some r
      | some s => if key cost r ≤ key cost s then some r else some s
    (answer, tail.2 + 1)

theorem measuredBest_spec (cost : Costs) (xs : List Route) :
    (measuredBest cost xs).1 = best cost xs ∧
    (measuredBest cost xs).2 = xs.length := by
  induction xs with
  | nil => exact ⟨rfl, rfl⟩
  | cons r rs ih => simp [measuredBest, best, ih.1, ih.2] <;> rfl

theorem measuredBest_bound (r : Route) (cost : Costs) :
    (measuredBest cost (candidates r)).2 ≤ 8 := by
  rw [(measuredBest_spec cost (candidates r)).2]
  exact Nat.le_trans (List.length_filter_le _ _) (by decide)

def exampleCosts (r : Route) : Nat :=
  if r.val = 2 then 2 else if r.val = 4 then 1 else 4

theorem covering_without_budget_can_change :
    covering 2 exampleCosts none = .ok 4 := by rfl

theorem select_without_budget_can_differ_from_table :
    Select (fun _ : Unit => some .clean) (some (fun _ _ => some 2))
      (some .covering) () (some .medium) .absent
      (.values (fun r => some (exampleCosts r))) = .ok 4 := by rfl

theorem assigned_missing_cost_without_budget :
    selectRoute .assigned 2 .absent (.values (fun _ => none)) =
      .error .invalidBudget := rfl

end Mars
