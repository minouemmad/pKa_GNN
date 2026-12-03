// DeprotEnergy.groovy (plain script): per-site AMOEBA/GK end-state energies for every titratable residue.
// usage: ffxc DeprotEnergy.groovy <constant-pH PDB> <out.csv>
// Background: Asp/Glu/His lambda=0 (deprotonated/neutral), Lys/Cys lambda=1 (protonated), tautomer lambda=1.
// For each site, evaluates every (titration, tautomer) end state with all other sites at background.
import ffx.potential.ForceFieldEnergy
import ffx.potential.MolecularAssembly
import ffx.potential.bonded.Residue
import ffx.potential.extended.ExtendedSystem
import ffx.potential.utils.PotentialsUtils
import java.util.logging.Logger

Logger log = Logger.getLogger("DeprotEnergy")
List<String> a = (binding.hasVariable("args") ? binding.getVariable("args") : []) as List<String>
String filename = a[0]; String out = a.size() > 1 ? a[1] : "deprot.csv"
Set<String> only = a.size() > 2 ? (new File(a[2]).readLines().findAll { it.trim() } as Set) : null
MolecularAssembly mola = new PotentialsUtils().open(filename)
ForceFieldEnergy ffe = mola.getPotentialEnergy()
ExtendedSystem esv = new ExtendedSystem(mola, 7.0, null)
ffe.attachExtendedSystem(esv)
List<Residue> titr = esv.getTitratingResidueList()
Set<String> acid = ['ASP','ASH','ASD','GLU','GLH','GLD','HIS','HID','HIE'] as Set
Map<Residue, Double> bg = [:]
for (Residue r : titr) {
  double l = acid.contains(r.getName()) ? 0.0d : 1.0d
  esv.setTitrationLambda(r, l)
  if (esv.isTautomer(r)) esv.setTautomerLambda(r, 1.0d)
  bg[r] = l
}
double[] x = new double[ffe.getNumberOfVariables()]
ffe.getCoordinates(x)
def eval = { ->
  double e = ffe.energy(x, false)
  [e, ffe.getVanDerWaalsEnergy(), ffe.getPermanentMultipoleEnergy(), ffe.getPolarizationEnergy(),
   ffe.getSolvationEnergy(), ffe.getEsvBiasEnergy()]
}
long t0 = System.nanoTime()
new File(out).withWriter { w ->
  w.writeLine("chain,resnum,aa3,titr,taut,total,vdw,perm,pol,solv,bias")
  for (Residue r : titr) {
    if (only != null && !only.contains(r.getChainID().toString() + ":" + r.getResidueNumber())) continue
    List<Double> tauts = esv.isTautomer(r) ? [0.0d, 1.0d] : [1.0d]
    for (double tl : [0.0d, 1.0d]) {
      for (double ta : tauts) {
        esv.setTitrationLambda(r, tl)
        if (esv.isTautomer(r)) esv.setTautomerLambda(r, ta)
        def c = eval()
        w.writeLine(([r.getChainID(), r.getResidueNumber(), r.getName(), tl, ta] + c).join(","))
      }
    }
    esv.setTitrationLambda(r, bg[r])
    if (esv.isTautomer(r)) esv.setTautomerLambda(r, 1.0d)
    w.flush()
  }
}
log.info(String.format(" DeprotEnergy: %d sites in %.1f s", titr.size(), (System.nanoTime() - t0) * 1e-9))
