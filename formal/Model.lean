import Std

namespace Mars

inductive InputType where
  | typography | patch | clean | unknown
  deriving DecidableEq, Repr

inductive Profile where
  | strong | medium | weak
  deriving DecidableEq, Repr

abbrev Route := Fin 8

def routes : List Route := List.finRange 8

def inputTypes : List InputType := [.typography, .patch, .clean, .unknown]
def profiles : List Profile := [.strong, .medium, .weak]

inductive Mode where
  | assigned | covering
  deriving DecidableEq, Repr

inductive SelectionError where
  | invalidInput | invalidProfile | invalidConfig | invalidBudget | infeasible
  deriving DecidableEq, Repr

abbrev Result := Except SelectionError Route

/-- Costs are nonnegative integer units; only their order is used. -/
abbrev Costs := Route → Nat

/-- Validation tags separate absent, malformed, and valid numeric arguments. -/
inductive Budget where
  | absent | invalid | value (amount : Nat)
  deriving DecidableEq, Repr

inductive Measurements where
  | absent | invalid | values (cost : Route → Option Nat)

abbrev Table := InputType → Profile → Option Route

def tableComplete (table : Table) : Bool :=
  inputTypes.all fun a => profiles.all fun m => (table a m).isSome

def projectTable (a : InputType) (m : Profile) : Option Route := some <|
  match a, m with
  | .typography, .strong => 0
  | .typography, .medium => 2
  | .typography, .weak => 4
  | .patch, .strong | .patch, .medium => 3
  | .patch, .weak => 7
  | .clean, _ => 0
  | .unknown, .strong => 2
  | .unknown, .medium => 4
  | .unknown, .weak => 7

/-- Factory IDs D0–D7: ∅, R, A, S, AR, SR, SA, SAR. -/
def adapters (r : Route) : List Nat :=
  match r.val with
  | 0 => []
  | 1 => [1]
  | 2 => [2]
  | 3 => [3]
  | 4 => [2, 1]
  | 5 => [3, 1]
  | 6 => [3, 2]
  | _ => [3, 2, 1]

def covers (candidate required : Route) : Bool :=
  (adapters required).all fun a => (adapters candidate).contains a

def candidates (required : Route) : List Route :=
  routes.filter fun d => covers d required

/-- This key has exactly the lexicographic order (cost, factory ID). -/
def key (cost : Costs) (r : Route) : Nat := 8 * cost r + r.val

def best (cost : Costs) : List Route → Option Route
  | [] => none
  | r :: rs =>
    match best cost rs with
    | none => some r
    | some s => if key cost r ≤ key cost s then some r else some s

def allowed (budget : Option Nat) (amount : Nat) : Prop :=
  match budget with
  | none => True
  | some b => amount ≤ b

instance (budget : Option Nat) (amount : Nat) : Decidable (allowed budget amount) :=
  match budget with
  | none => isTrue True.intro
  | some _ => inferInstanceAs (Decidable (_ ≤ _))

def assigned (r : Route) (cost : Costs) (budget : Option Nat) : Result :=
  if allowed budget (cost r) then .ok r else .error .infeasible

/-- A global covering minimum is admissible iff any covering route is. -/
def covering (r : Route) (cost : Costs) (budget : Option Nat) : Result :=
  match best cost (candidates r) with
  | none => .error .infeasible
  | some d => if allowed budget (cost d) then .ok d else .error .infeasible

def selectRoute (mode : Mode) (r : Route) (budget : Budget)
    (measurements : Measurements) : Result :=
  match budget, measurements with
  | .invalid, _ | _, .invalid => .error .invalidBudget
  | .absent, .absent => .ok r
  | .value _, .absent => .error .invalidBudget
  | budget, .values costs =>
    let bound := match budget with | .value b => some b | _ => none
    match mode with
    | .assigned =>
      match costs r with
      | none => .error .invalidBudget
      | some c => if allowed bound c then .ok r else .error .infeasible
    | .covering =>
      if routes.all (fun d => (costs d).isSome) then
        covering r (fun d => (costs d).getD 0) bound
      else .error .invalidBudget

/-- Select starts at a fixed classifier's result and stops before inference.
`none` table/mode/profile and classifier failure encode validation errors. -/
def Select {Image : Type} (classifier : Image → Option InputType)
    (table : Option Table) (mode : Option Mode) (image : Image)
    (profile : Option Profile) (budget : Budget) (costs : Measurements) : Result := do
  let a ← match classifier image with
    | none => .error .invalidInput
    | some a => .ok a
  let m ← match profile with
    | none => .error .invalidProfile
    | some m => .ok m
  let t ← match table with
    | none => .error .invalidConfig
    | some t => if tableComplete t then .ok t else .error .invalidConfig
  let md ← match mode with
    | none => .error .invalidConfig
    | some md => .ok md
  match t a m with
  | none => .error .invalidConfig
  | some r => selectRoute md r budget costs

end Mars
