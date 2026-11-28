import Lake
open Lake DSL

package marsFormal where
  moreLeanArgs := #["-DautoImplicit=false"]

lean_lib MarsFormal where
  roots := #[`Model, `Proofs, `Axioms]

@[default_target]
lean_exe select_csv where
  root := `Main
