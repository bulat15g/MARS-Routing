import Proofs

open Mars

def outcome : Result → String
  | .ok r => s!"D{r.val}"
  | .error .invalidInput => "InvalidInput"
  | .error .invalidProfile => "InvalidProfile"
  | .error .invalidConfig => "InvalidConfig"
  | .error .invalidBudget => "InvalidBudget"
  | .error .infeasible => "Infeasible"

/-- 0: absent; 1: invalid; 2..257: all 256 binary cost vectors;
258: empty map; 259..266: one measured route; 267: nonmonotone 2/1 example. -/
def gridCosts (n : Nat) : Measurements :=
  if n = 0 then .absent
  else if n = 1 then .invalid
  else if n ≤ 257 then .values fun r => some (((n - 2) / 2 ^ r.val) % 2)
  else if n = 258 then .values fun _ => none
  else if n ≤ 266 then .values fun r => if r.val = n - 259 then some 1 else none
  else .values fun r => some (if r.val = 2 then 2 else if r.val = 4 then 1 else 4)

def gridBudget : Nat → Budget
  | 0 => .absent
  | 1 => .value 0
  | 2 => .value 1
  | 3 => .value 2
  | _ => .invalid

/-- Nine valid tables, then a missing-cell table and a malformed table. -/
def gridTable (n : Nat) : Option Table :=
  if h : n < 8 then some (fun _ _ => some ⟨n, h⟩)
  else if n = 8 then some projectTable
  else if n = 9 then some (fun a m =>
    if a = .unknown ∧ m = .weak then none else projectTable a m)
  else none

def gridInput : Nat → Option InputType
  | 0 => some .typography
  | 1 => some .patch
  | 2 => some .clean
  | 3 => some .unknown
  | _ => none

def gridProfile : Nat → Option Profile
  | 0 => some .strong
  | 1 => some .medium
  | 2 => some .weak
  | _ => none

def gridMode : Nat → Option Mode
  | 0 => some .assigned
  | 1 => some .covering
  | _ => none

def main : IO Unit := do
  let out ← IO.getStdout
  out.putStrLn "table,input,profile,mode,budget,cost_case,outcome"
  -- The full Cartesian product; every outcome is computed by Select.
  for t in List.range 11 do
    for a in List.range 5 do
      for m in List.range 4 do
        for md in List.range 3 do
          for b in List.range 5 do
            for l in List.range 268 do
              let result := Select (fun x => gridInput x) (gridTable t)
                (gridMode md) a (gridProfile m) (gridBudget b) (gridCosts l)
              out.putStrLn s!"{t},{a},{m},{md},{b},{l},{outcome result}"
