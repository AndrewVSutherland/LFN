// The Prym varieties of data/all_surfaces_1500.gp, shared by find_covers.m and verify_covers.m.
//
// PRYM_LABELS lists the labels N_k of the 13 generic L-functions whose known surface is given as [X]/E:
// the k-th L-function of conductor N in data/allsols1500_extended.txt (counting from 0), the label of
// jacobians/lpolys/lpolys_N_k.txt.  Each conductor N has exactly one such entry in all_surfaces_1500.gp.
// PrymDescription(root, label), for the top directory root, returns the parts X, E and d of the
// description "[X]/E" or "[X]/E twisted by d" of that entry: X is either "[F]" for a plane quartic
// F(x,y,z) = 0 or "[f,h]" for y^2 + h(x)y = f(x), E is a Cremona label of an isogeny class or a list
// of a-invariants, and the surface is the quadratic twist by d (d = 1 if absent) of the Prym variety
// of X over a curve of genus 1 whose Jacobian is in the isogeny class E.  That curve is an elliptic
// curve of the class, except for 1274_1, where it has no rational point (pryms/covers.m gives it).

PRYM_LABELS := ["550_0", "561_1", "665_0", "702_1", "737_0", "945_1", "969_1", "1026_3", "1210_0",
                "1274_1", "1298_3", "1397_0", "1456_1"];

function PrymDescription(root, label)
  N := StringToInteger(Split(label, "_")[1]);
  found := [];
  for line in Split(Read(root cat "/data/all_surfaces_1500.gp"), "\n") do
    ok, _, sub := Regexp("^\\[([0-9]+),[-+]1,\"([^\"]*)\"", line);
    if ok and StringToInteger(sub[1]) eq N and "/" in sub[2] then Append(~found, sub[2]); end if;
  end for;
  error if #found ne 1, "expected one Prym entry of conductor", N, "in all_surfaces_1500.gp, found", #found;
  desc := found[1]; d := 1;
  ok, _, sub := Regexp("^(.*) twisted by (-?[0-9]+)$", desc);
  if ok then desc := sub[1]; d := StringToInteger(sub[2]); end if;
  parts := Split(desc, "/");
  error if #parts ne 2 or " " in desc, "cannot parse the description", found[1];
  return parts[1], parts[2], d;
end function;

// The target's local factors: jacobians/lpolys/lpolys_<label>.txt has a line p,a1,a2 (the full factor
// 1 + a1 T + a2 T^2 + p a1 T^3 + p^2 T^4) or p,a1 (its linear coefficient) for each good prime p < 1000.
function TargetFactors(root, label)
  out := [];
  for line in Split(Read(root cat "/jacobians/lpolys/lpolys_" cat label cat ".txt"), "\n") do
    if #line gt 0 then Append(~out, [StringToInteger(s) : s in Split(line, ",")]); end if;
  end for;
  return out;
end function;
