import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";

const REPO_ROOT = path.resolve(import.meta.dirname, "..", "..");
const CACHE_ROOT = path.join(REPO_ROOT, "e2e", ".fixture-cache", "wiki-demo-v1");

interface SeedTopic {
  domain: string;
  category: string;
  infoboxType: string;
  vocab: string[];
  articles: Array<{
    title: string;
    lead: string;
    sectionTitle: string;
    body: string;
    facts: Record<string, string>;
  }>;
}

const TOPICS: SeedTopic[] = [
  {
    domain: "Information Theory & Compression",
    category: "Information theory",
    infoboxType: "Infobox algorithm",
    vocab: ["entropy", "bitstream", "prefix-free", "codeword", "Markov", "surprisal", "probability", "decoder"],
    articles: [
      {
        title: "Claude Shannon",
        lead: "'''Claude Elwood Shannon''' (1916–2001) was an American mathematician and electrical engineer known as the father of [[Information theory]].",
        sectionTitle: "Source coding theorem",
        body: "In 1948 Shannon proved that the minimum average codeword length per symbol equals the source entropy H. Modern [[Huffman coding]], [[Arithmetic coding]], and [[Range coding]] directly approach this bound by modeling conditional symbol probabilities with a [[Markov chain]].",
        facts: { field: "Information Theory", known_for: "Shannon entropy, Source coding theorem", born: "1916" },
      },
      {
        title: "Huffman coding",
        lead: "'''Huffman coding''' is an optimal symbol-by-symbol [[Prefix code]] invented by David A. Huffman in 1952.",
        sectionTitle: "Binary tree construction",
        body: "Huffman coding merges the two lowest-probability symbols bottom-up into a binary tree. Frequent symbols receive short bit codewords while rare symbols receive longer codewords. Unlike [[Arithmetic coding]], integer bit lengths introduce up to one bit of redundancy per symbol.",
        facts: { inventor: "David A. Huffman", year: "1952", class: "Prefix-free entropy code" },
      },
      {
        title: "Arithmetic coding",
        lead: "'''Arithmetic coding''' encodes an entire message into a single fractional interval inside [0, 1) according to conditional symbol probabilities.",
        sectionTitle: "Fractional bits and sort order",
        body: "By subdividing the probability interval recursively, arithmetic coding spends nearly -log2(P) fractional bits per symbol and naturally preserves lexicographical sort order when symbols are ordered along the cumulative distribution function.",
        facts: { class: "Fractional entropy coder", property: "Sort-preserving", optimality: "Asymptotically optimal" },
      },
      {
        title: "Information theory",
        lead: "'''Information theory''' is the mathematical study of quantification, storage, and lossless compression of digital signals, founded by [[Claude Shannon]].",
        sectionTitle: "Entropy and cross-entropy",
        body: "Self-information or surprisal of an event with probability P is -log2(P) bits. Expected surprisal under the true distribution is Shannon entropy, whereas expected bit length under an approximate model Q is the cross-entropy H(P, Q).",
        facts: { founder: "Claude Shannon", year: "1948", core_metrics: "Entropy, Cross-entropy, KL divergence" },
      },
      {
        title: "Range coding",
        lead: "'''Range coding''' is a byte-renormalized formulation of [[Arithmetic coding]] designed for high-throughput software codecs.",
        sectionTitle: "Byte-aligned renormalization",
        body: "Instead of emitting one bit at a time, a range coder shifts out whole bytes whenever the top byte of the low and high interval bounds match, combining near-optimal fractional compression with fast table-driven decoding.",
        facts: { class: "Entropy coder", renormalization: "Byte-wise", relation: "Equivalent to arithmetic coding" },
      },
      {
        title: "Markov chain",
        lead: "A '''Markov chain''' is a stochastic process where the conditional probability of the next symbol depends only on the most recent k context symbols.",
        sectionTitle: "Variable-order context models",
        body: "In [[Data compression]], pruned order-k Markov state machines estimate P(s | context) with Witten-Bell or escape-backoff smoothing. Both encoder and decoder track the identical recent symbol history in lockstep with zero overhead.",
        facts: { inventor: "Andrey Markov", property: "Memoryless transition", application: "PPM text compression" },
      },
      {
        title: "LZ77 and LZ78",
        lead: "'''LZ77''' and '''LZ78''' are dictionary-based lossless [[Data compression]] algorithms published by Abraham Lempel and Jacob Ziv in 1977 and 1978.",
        sectionTitle: "Sliding-window backreferences",
        body: "LZ77 replaces repeated substrings with compact (length, distance) pointers into a sliding window of recently seen bytes. Pairing LZ77 backreferences with an entropy coder like [[Range coding]] captures both long-range repetition and local symbol statistics.",
        facts: { authors: "Lempel and Ziv", year: "1977", mechanism: "Sliding-window backreferences" },
      },
      {
        title: "Kolmogorov complexity",
        lead: "'''Kolmogorov complexity''' measures the length of the shortest computer program that outputs a given string.",
        sectionTitle: "Minimum description length",
        body: "While exact Kolmogorov complexity is uncomputable, the Minimum Description Length (MDL) principle approximates it by minimizing model dictionary bits plus encoded data bits, guiding unsupervised clustering and tree splits in [[Information theory]].",
        facts: { pioneer: "Andrey Kolmogorov", relation: "MDL principle", domain: "Algorithmic information theory" },
      },
      {
        title: "Source coding theorem",
        lead: "Shannon's '''source coding theorem''' establishes that N i.i.d. symbols with entropy H cannot be compressed below N*H bits without information loss.",
        sectionTitle: "Asymptotic equipartition",
        body: "Typical sequences carry almost all probability mass and number roughly 2^(N*H). Any lossless [[Prefix code]] or [[Arithmetic coding]] scheme must therefore average at least H bits per symbol.",
        facts: { author: "Claude Shannon", bound: "N * H bits", domain: "Lossless compression" },
      },
      {
        title: "Prefix code",
        lead: "A '''prefix code''' is a variable-length code system in which no valid codeword is a prefix of any other codeword in the alphabet.",
        sectionTitle: "Instantaneous decoding",
        body: "Because codewords are self-delimiting, a decoder reads symbols immediately from a bitstream without separator tokens. [[Huffman coding]] and Garsia-Wachs alphabetic trees are canonical examples of prefix-free codes.",
        facts: { property: "Instantaneously decodable", inequality: "Kraft-McMillan", examples: "Huffman, Garsia-Wachs" },
      },
      {
        title: "Data compression",
        lead: "'''Data compression''' encodes information using fewer bits than its raw representation by exploiting statistical redundancy.",
        sectionTitle: "Modeling versus coding",
        body: "Modern lossless compressors separate statistical modeling (such as [[Markov chain]] predictors or neural networks) from entropy coding (such as [[Range coding]] or [[Huffman coding]]), enabling modular codec banks and random-access archives.",
        facts: { types: "Lossless and Lossy", stages: "Modeling + Entropy Coding", limit: "Shannon entropy" },
      },
      {
        title: "Kraft's inequality",
        lead: "'''Kraft's inequality''' gives a necessary and sufficient condition for the existence of a [[Prefix code]] with a given set of codeword lengths.",
        sectionTitle: "Dyadic length budget",
        body: "For a binary alphabet, codeword lengths l_i satisfy sum(2^(-l_i)) <= 1. Each short codeword consumes a larger fraction of the dyadic probability budget, directly linking bit lengths to implied probabilities 2^(-l_i).",
        facts: { formula: "sum(2^-l_i) <= 1", domain: "Coding theory", application: "Prefix-free trees" },
      },
    ],
  },
  {
    domain: "Astrophysics & Cosmology",
    category: "Astrophysics",
    infoboxType: "Infobox astronomical object",
    vocab: ["spacetime", "gravity", "stellar", "galaxy", "luminosity", "radiation", "redshift", "relativistic"],
    articles: [
      {
        title: "Black hole",
        lead: "A '''black hole''' is a region of spacetime where gravity is so intense that neither matter nor electromagnetic radiation can escape beyond the [[Event horizon]].",
        sectionTitle: "Relativistic collapse",
        body: "Predicted by [[General relativity]], stellar-mass black holes form when massive stars exhaust nuclear fusion and undergo a [[Supernova]]. Supermassive black holes anchor galactic centers and power luminous [[Quasar]] accretion disks.",
        facts: { boundary: "Event horizon", theory: "General relativity", radiation: "Hawking radiation" },
      },
      {
        title: "Neutron star",
        lead: "A '''neutron star''' is the collapsed degenerate core of a massive supergiant star left behind after a core-collapse [[Supernova]].",
        sectionTitle: "Degenerate neutron matter",
        body: "Packing more than a solar mass into a radius of roughly twelve kilometers, a neutron star exhibits extreme magnetic fields and rapid rotation. Magnetized spinning neutron stars are observed from Earth as periodic [[Pulsar]] beacons.",
        facts: { radius: "~12 km", mass: "1.4–2.1 solar masses", density: "Nuclear density" },
      },
      {
        title: "Supernova",
        lead: "A '''supernova''' is a cataclysmic stellar explosion that briefly outshines an entire host galaxy and synthesizes heavy chemical elements.",
        sectionTitle: "Core collapse and nucleosynthesis",
        body: "Type II supernovae occur when iron cores collapse into a [[Neutron star]] or [[Black hole]], while Type Ia supernovae act as standardizable candles for measuring cosmological [[Redshift]] and cosmic expansion.",
        facts: { energy: "~10^44 joules", remnants: "Neutron star or Black hole", role: "Heavy element synthesis" },
      },
      {
        title: "General relativity",
        lead: "'''General relativity''' is Albert Einstein's geometric theory of gravitation published in 1915, describing gravity as the curvature of four-dimensional spacetime.",
        sectionTitle: "Einstein field equations",
        body: "Matter and energy curve spacetime, guiding the geodesics of planets, light rays, and binary stars. General relativity predicts [[Black hole]] horizons, gravitational lensing, and propagating [[Gravitational wave]] ripples.",
        facts: { author: "Albert Einstein", year: "1915", predictions: "Gravitational waves, Black holes" },
      },
      {
        title: "Dark matter",
        lead: "'''Dark matter''' is a hypothetical non-luminous form of matter inferred from galactic rotation curves, gravitational lensing, and the [[Cosmic microwave background]].",
        sectionTitle: "Galactic halos and structure formation",
        body: "Accounting for roughly eighty-five percent of cosmic matter, cold dark matter forms gravitational potential wells that seeded early galaxies and large-scale cosmic filaments after the [[Big Bang]].",
        facts: { cosmic_share: "~27% of mass-energy", interaction: "Gravitational", evidence: "Rotation curves, CMB" },
      },
      {
        title: "Cosmic microwave background",
        lead: "The '''cosmic microwave background''' (CMB) is thermal relic electromagnetic radiation filling all of observable space from 380,000 years after the [[Big Bang]].",
        sectionTitle: "Acoustic oscillations",
        body: "With an almost uniform blackbody temperature of 2.725 kelvin, tiny microkelvin anisotropies in the CMB encode the primordial density fluctuations, spatial flatness, and abundance of [[Dark matter]] in the early universe.",
        facts: { temperature: "2.725 K", epoch: "Recombination (z ~ 1100)", discovery: "1964" },
      },
      {
        title: "Event horizon",
        lead: "An '''event horizon''' is a causal boundary in spacetime beyond which light and information cannot reach an external observer.",
        sectionTitle: "Schwarzschild radius",
        body: "For a non-rotating [[Black hole]] of mass M, the event horizon sits at the Schwarzschild radius r_s = 2GM/c^2. As an infalling clock approaches the horizon, distant observers measure extreme gravitational redshift.",
        facts: { radius_formula: "2GM / c^2", property: "One-way causal boundary", theory: "General relativity" },
      },
      {
        title: "Pulsar",
        lead: "A '''pulsar''' is a rapidly rotating, highly magnetized [[Neutron star]] that sweeps beams of radio and gamma radiation across space like a cosmic lighthouse.",
        sectionTitle: "Precision relativistic timing",
        body: "Millisecond pulsars spin hundreds of times per second with atomic-clock stability. Binary pulsar orbital decay provided the first indirect confirmation of [[Gravitational wave]] energy loss predicted by [[General relativity]].",
        facts: { period: "1.4 ms – 10 s", emission: "Radio, X-ray, Gamma", progenitor: "Neutron star" },
      },
      {
        title: "Gravitational wave",
        lead: "A '''gravitational wave''' is a transverse ripple in spacetime curvature propagating at the speed of light from accelerating asymmetric masses.",
        sectionTitle: "Laser interferometry",
        body: "Directly detected in 2015 by LIGO from a coalescing binary [[Black hole]] system, gravitational waves open an independent observational window onto [[Neutron star]] mergers and strong-field [[General relativity]].",
        facts: { speed: "Speed of light (c)", first_detection: "GW150914 (2015)", detector: "LIGO / Virgo" },
      },
      {
        title: "Quasar",
        lead: "A '''quasar''' (quasi-stellar object) is an extraordinarily luminous active galactic nucleus powered by gas accreting onto a supermassive [[Black hole]].",
        sectionTitle: "Relativistic jets and high redshift",
        body: "Visible across billions of light-years of cosmic distance, quasars outshine their surrounding host galaxies by factors of hundreds and illuminate intergalactic hydrogen clouds along their line of sight.",
        facts: { engine: "Supermassive black hole", luminosity: "Up to 10^40 watts", distance: "Cosmological redshift" },
      },
      {
        title: "Exoplanet",
        lead: "An '''exoplanet''' is a planet orbiting a star outside our Solar System, discovered primarily through transit photometry and radial-velocity spectroscopy.",
        sectionTitle: "Atmospheric characterization",
        body: "Over five thousand exoplanets span hot Jupiters, super-Earths, and temperate rocky worlds within circumstellar habitable zones. Space telescopes measure starlight filtering through exoplanet atmospheres during transits.",
        facts: { confirmed: "5,500+", methods: "Transit, Radial velocity", focus: "Habitable zones" },
      },
      {
        title: "Big Bang",
        lead: "The '''Big Bang''' model describes the expansion of the observable universe from an extraordinarily hot, dense primordial state 13.8 billion years ago.",
        sectionTitle: "Expansion and primordial nucleosynthesis",
        body: "Supported by Hubble-Lemaitre galactic redshift, light-element abundances of hydrogen and helium, and the [[Cosmic microwave background]], Big Bang cosmology traces cosmic evolution from inflation to galaxy formation.",
        facts: { age: "13.8 billion years", evidence: "Hubble expansion, CMB", framework: "Lambda-CDM" },
      },
    ],
  },
  {
    domain: "Classical History & Rome",
    category: "Ancient Rome",
    infoboxType: "Infobox historical event",
    vocab: ["senate", "consul", "legion", "province", "emperor", "republic", "Mediterranean", "citizen"],
    articles: [
      {
        title: "Roman Republic",
        lead: "The '''Roman Republic''' (509–27 BC) was the era of classical Roman civilization governed by elected magistrates and the [[Roman Senate]].",
        sectionTitle: "Mixed constitution and expansion",
        body: "Executive power rested with two annual consuls checked by tribunes of the plebs and aristocratic senators. Through the [[Punic Wars]] and disciplined [[Roman Legion]] campaigns, the Republic came to dominate the entire Mediterranean basin.",
        facts: { period: "509–27 BC", capital: "Rome", legislature: "Roman Senate and Assemblies" },
      },
      {
        title: "Julius Caesar",
        lead: "'''Gaius Julius Caesar''' (100–44 BC) was a Roman statesman, general, and author whose conquest of Gaul and civil war victory transformed the [[Roman Republic]].",
        sectionTitle: "Crossing the Rubicon",
        body: "Commanding veteran legions in Gaul, Caesar defied the [[Roman Senate]] by crossing the Rubicon in 49 BC. Appointed dictator perpetuo, he reformed the calendar and provincial administration before his assassination on the Ides of March.",
        facts: { born: "100 BC", died: "44 BC", campaigns: "Gallic Wars, Civil War" },
      },
      {
        title: "Augustus",
        lead: "'''Augustus''' (63 BC – AD 14), born Gaius Octavius, was the founder of the [[Roman Empire]] and its first emperor, reigning from 27 BC until his death.",
        sectionTitle: "The Principate and Pax Romana",
        body: "Adopted heir of [[Julius Caesar]], Augustus defeated Mark Antony at Actium and established the Principate, preserving republican magistracies while consolidating military command and inaugurating two centuries of [[Pax Romana]].",
        facts: { reign: "27 BC – AD 14", title: "Princeps, Imperator", dynasty: "Julio-Claudian" },
      },
      {
        title: "Roman Senate",
        lead: "The '''Roman Senate''' was the enduring political council of elder statesmen that guided foreign policy, finances, and provincial governance across Rome's history.",
        sectionTitle: "Authority and decrees",
        body: "Although popular assemblies enacted statutes, the Senate's auctoritas and senatus consulta directed consuls, treasury outlays, and diplomatic treaties throughout the [[Roman Republic]] and early [[Roman Empire]].",
        facts: { founded: "Traditional 753 BC", meeting_place: "Curia Julia", members: "300–600 senators" },
      },
      {
        title: "Punic Wars",
        lead: "The '''Punic Wars''' (264–146 BC) were three decisive conflicts fought between the [[Roman Republic]] and the maritime empire of Carthage.",
        sectionTitle: "Hannibal and Mediterranean supremacy",
        body: "After contesting Sicily in the First Punic War, Carthaginian general Hannibal crossed the Alps and crushed Roman forces at the [[Battle of Cannae]]. Scipio Africanus's victory at Zama secured Roman hegemony over the western Mediterranean.",
        facts: { dates: "264–146 BC", belligerents: "Rome vs. Carthage", outcome: "Roman supremacy" },
      },
      {
        title: "Roman Empire",
        lead: "The '''Roman Empire''' (27 BC – AD 476 in the West) was the post-republican imperial state established by [[Augustus]] spanning Europe, North Africa, and the Near East.",
        sectionTitle: "Provincial administration and law",
        body: "Connected by paved highways, maritime trade, and civic [[Aqueduct]] engineering, the Empire integrated diverse provinces through Roman civil law, Latin and Greek urban culture, and frontier defense by the [[Roman Legion]].",
        facts: { founder: "Augustus", peak_extent: "AD 117 under Trajan", legacy: "Roman law, Romance languages" },
      },
      {
        title: "Pax Romana",
        lead: "'''Pax Romana''' ('Roman Peace') was an approximately two-hundred-year period of relative internal stability and economic prosperity across the [[Roman Empire]].",
        sectionTitle: "Trade and urban growth",
        body: "Extending from the accession of [[Augustus]] to the death of Marcus Aurelius, Pax Romana saw secure Mediterranean sea lanes, standardized silver coinage, monumental civic construction, and flourishing provincial cities.",
        facts: { duration: "27 BC – AD 180", catalyst: "Augustan settlement", hallmark: "Mediterranean trade" },
      },
      {
        title: "Roman Legion",
        lead: "The '''Roman Legion''' was the principal heavy infantry formation of the Roman military, numbering roughly five thousand citizen soldiers organized into ten cohorts.",
        sectionTitle: "Engineering and tactical discipline",
        body: "Trained in disciplined formation combat with pilum javelins and gladius swords, legionaries also constructed fortified marching camps, stone roads, and frontier walls across every province of the [[Roman Empire]].",
        facts: { strength: "~5,000 legionaries", subunits: "10 cohorts, 60 centuries", commander: "Legatus" },
      },
      {
        title: "Constantine the Great",
        lead: "'''Constantine I''' (AD 272–337) was a Roman emperor who legalized Christianity through the Edict of Milan and founded Constantinople as an eastern imperial capital.",
        sectionTitle: "Constantinople and imperial reform",
        body: "Following victory at the Milvian Bridge, Constantine reorganized the imperial currency with the gold solidus, separated civil and military provincial commands, and reshaped the late [[Roman Empire]] for a millennium.",
        facts: { reign: "AD 306–337", capital: "Constantinople", milestone: "Edict of Milan (313)" },
      },
      {
        title: "Battle of Cannae",
        lead: "The '''Battle of Cannae''' (216 BC) was a major engagement of the Second [[Punic Wars|Punic War]] in which Hannibal executed a classic double envelopment of a larger Roman army.",
        sectionTitle: "Tactical encirclement",
        body: "By allowing his bowed infantry center to yield while his heavy cavalry swept behind the Roman flanks, Hannibal trapped and destroyed eight legions, prompting the [[Roman Senate]] to adopt Fabian attrition tactics.",
        facts: { date: "August 2, 216 BC", location: "Apulia, Italy", commanders: "Hannibal vs. Paullus & Varro" },
      },
      {
        title: "Cicero",
        lead: "'''Marcus Tullius Cicero''' (106–43 BC) was a Roman statesman, lawyer, orator, and philosopher who defended the constitutional institutions of the late [[Roman Republic]].",
        sectionTitle: "Rhetoric and civic philosophy",
        body: "Serving as consul in 63 BC, Cicero exposed the Catilinarian conspiracy and authored Latin philosophical dialogues and speeches in the [[Roman Senate]] that shaped European prose and constitutional thought for centuries.",
        facts: { born: "106 BC", office: "Consul (63 BC)", works: "De Republica, Philippics" },
      },
      {
        title: "Aqueduct",
        lead: "A Roman '''aqueduct''' was a gravity-fed hydraulic channel engineered to carry fresh spring water over tens of kilometers into urban fountains, baths, and cisterns.",
        sectionTitle: "Hydraulic engineering",
        body: "Relying on precise shallow gradients, subterranean tunnels, concrete arches, and inverted siphons, eleven major aqueducts supplied ancient Rome with hundreds of millions of liters of water daily during the [[Pax Romana]].",
        facts: { principle: "Gravity gradient", material: "Roman concrete & masonry", purpose: "Urban water supply" },
      },
    ],
  },
  {
    domain: "Molecular Biology & Genetics",
    category: "Molecular biology",
    infoboxType: "Infobox biological process",
    vocab: ["nucleotide", "enzyme", "codon", "ribosome", "chromosome", "protein", "cellular", "genome"],
    articles: [
      {
        title: "DNA replication",
        lead: "'''DNA replication''' is the semiconservative cellular process by which a double-stranded DNA molecule is copied into two identical daughter duplexes prior to [[Mitosis]].",
        sectionTitle: "Leading and lagging strands",
        body: "Helicase unwinds the double helix at replication forks while DNA polymerase synthesizes new complementary strands in the 5'-to-3' direction, producing continuous leading strands and Okazaki fragments on the lagging strand.",
        facts: { mechanism: "Semiconservative", key_enzyme: "DNA polymerase", phase: "S phase of cell cycle" },
      },
      {
        title: "Messenger RNA",
        lead: "'''Messenger RNA''' (mRNA) is a single-stranded ribonucleic acid transcript that carries genetic coding sequences from chromosomal DNA to the [[Ribosome]].",
        sectionTitle: "Processing and translation",
        body: "Synthesized during [[Transcription biology|transcription]] by RNA polymerase, eukaryotic pre-mRNA receives a 5' cap, undergoes intron splicing, and gains a poly-A tail before ribosomal translation into a polypeptide chain.",
        facts: { role: "Genetic template", monomer: "Ribonucleotides (A, U, G, C)", destination: "Ribosome" },
      },
      {
        title: "Ribosome",
        lead: "The '''ribosome''' is a ribonucleoprotein molecular machine present in all living cells that translates [[Messenger RNA]] codons into folded polypeptide chains.",
        sectionTitle: "Peptide bond catalysis",
        body: "Composed of large and small subunits containing ribosomal RNA and proteins, the ribosome pairs transfer RNA anticodons with mRNA triplets according to the [[Genetic code]] and catalyzes peptide bond formation.",
        facts: { composition: "rRNA + proteins", function: "Protein translation", sites: "A, P, and E sites" },
      },
      {
        title: "CRISPR gene editing",
        lead: "'''CRISPR-Cas9''' is a programmable RNA-guided genome editing system adapted from bacterial adaptive immunity to introduce targeted DNA modifications.",
        sectionTitle: "Guide RNA targeting",
        body: "A synthetic guide RNA directs the Cas9 endonuclease to a complementary twenty-nucleotide locus adjacent to a PAM motif, creating a double-strand break repaired via cellular homology-directed repair or base editing.",
        facts: { enzyme: "Cas9 endonuclease", targeting: "Guide RNA (gRNA)", application: "Precision genome editing" },
      },
      {
        title: "Transcription biology",
        lead: "'''Transcription''' is the enzymatic synthesis of an RNA strand complementary to a template DNA sequence, initiating cellular gene expression.",
        sectionTitle: "Promoters and RNA polymerase",
        body: "Transcription factors assemble at promoter motifs to recruit RNA polymerase, which unwinds the chromatin duplex and elongates a [[Messenger RNA]] transcript until reaching a termination signal.",
        facts: { enzyme: "RNA polymerase", product: "mRNA, tRNA, rRNA", regulation: "Promoters & enhancers" },
      },
      {
        title: "Protein folding",
        lead: "'''Protein folding''' is the physical process by which a linear polypeptide chain synthesized by the [[Ribosome]] assumes its functional three-dimensional native structure.",
        sectionTitle: "Chaperones and energy landscapes",
        body: "Driven by hydrophobic collapse, hydrogen bonding, and electrostatic interactions, proteins navigate funnel-shaped free-energy landscapes, often assisted by molecular chaperones to prevent misfolding and aggregation.",
        facts: { structures: "Alpha helix, Beta sheet", helpers: "Molecular chaperones", driving_force: "Hydrophobic effect" },
      },
      {
        title: "Enzyme catalysis",
        lead: "'''Enzymes''' are biological macromolecular catalysts—predominantly folded proteins—that accelerate biochemical reactions by lowering activation energy barriers.",
        sectionTitle: "Active sites and kinetics",
        body: "By stabilizing transition states inside stereospecific active pockets, enzymes achieve million-fold rate enhancements under mild cellular temperatures and pH, obeying Michaelis-Menten saturation kinetics.",
        facts: { mechanism: "Transition-state stabilization", model: "Michaelis-Menten", specificity: "Stereospecific" },
      },
      {
        title: "Mitosis",
        lead: "'''Mitosis''' is the eukaryotic nuclear division process that segregates replicated sister chromatids equally into two genetically identical daughter nuclei.",
        sectionTitle: "Spindle checkpoints",
        body: "Following [[DNA replication]], condensed [[Chromosome]] pairs align at the metaphase plate on microtubule spindles before anaphase separation ensures faithful genomic inheritance across somatic tissues.",
        facts: { stages: "Prophase, Metaphase, Anaphase, Telophase", outcome: "Two diploid nuclei", cytoskeleton: "Microtubules" },
      },
      {
        title: "Genetic code",
        lead: "The '''genetic code''' is the nearly universal set of triplet nucleotide rules mapping sixty-four [[Messenger RNA]] codons to twenty standard amino acids and stop signals.",
        sectionTitle: "Degeneracy and wobble pairing",
        body: "Because multiple synonymous codons specify the same amino acid, the genetic code buffers single-base point mutations at the third wobble position during ribosomal translation.",
        facts: { codons: "64 triplets", amino_acids: "20 standard", start_codon: "AUG (Methionine)" },
      },
      {
        title: "Chromosome",
        lead: "A '''chromosome''' is a compact nucleoprotein structure packaging long genomic DNA molecules around histone octamers inside the eukaryotic cell nucleus.",
        sectionTitle: "Chromatin architecture",
        body: "Nucleosome arrays fold into chromatin fibers whose chemical histone modifications dynamically regulate accessibility for [[Transcription biology|transcription]] and [[DNA replication]].",
        facts: { packaging: "DNA + Histone nucleosomes", human_count: "23 pairs", tips: "Telomeres" },
      },
      {
        title: "ATP synthase",
        lead: "'''ATP synthase''' is a rotary transmembrane enzyme complex that harnesses electrochemical proton gradients to synthesize adenosine triphosphate (ATP).",
        sectionTitle: "Chemiosmotic rotary catalysis",
        body: "Proton flow across the inner mitochondrial membrane spins the F0 rotor ring, driving conformational cycles in the catalytic F1 headpiece that phosphorylate ADP into cellular energy currency.",
        facts: { location: "Inner mitochondrial membrane", drive: "Proton-motive force", product: "ATP" },
      },
      {
        title: "Polymerase chain reaction",
        lead: "'''Polymerase chain reaction''' (PCR) is a thermal-cycling laboratory technique that exponentially amplifies a targeted DNA segment into billions of copies.",
        sectionTitle: "Thermal cycling stages",
        body: "Repeated cycles of high-temperature denaturation, oligonucleotide primer annealing, and thermostable Taq DNA polymerase extension enable rapid genomic diagnostics, sequencing, and [[CRISPR gene editing]] verification.",
        facts: { inventor: "Kary Mullis", enzyme: "Taq polymerase", amplification: "Exponential (2^n)" },
      },
    ],
  },
];

function slugify(title: string): string {
  return title.replace(/[^a-zA-Z0-9]+/g, "_").replace(/^_|_$/g, "");
}

function buildWikitext(topic: SeedTopic, art: SeedTopic["articles"][number]): string {
  const infoboxLines = Object.entries(art.facts)
    .map(([k, v]) => `| ${k} = ${v}`)
    .join("\n");
  const keywords = topic.vocab.join(", ");
  return `{{${topic.infoboxType}
| name = ${art.title}
| domain = ${topic.domain}
${infoboxLines}
}}
${art.lead}

== ${art.sectionTitle} ==
${art.body}

== Domain Context ==
Within ${topic.domain}, key concepts include ${keywords}. Research across ${art.title} connects theoretical models with empirical measurements and foundational terminology in ${topic.category}.

[[Category:${topic.category}]]
[[Category:${topic.domain}]]`;
}

function findEcdcBinary(): string {
  for (const rel of ["target/release/ecdc", "target/debug/ecdc"]) {
    const p = path.join(REPO_ROOT, rel);
    if (existsSync(p)) return p;
  }
  throw new Error("ecdc binary not found; run cargo build --release -p entropy-codec-cli");
}

function ensureArchiveCodec(ecdcBin: string, outCodecPath: string, sampleText: string): void {
  const prebuilt = path.join(REPO_ROOT, "library", "markov-english-o6-range", "markov-english-o6-range.ecdc");
  if (existsSync(prebuilt)) {
    copyFileSync(prebuilt, outCodecPath);
    return;
  }
  const tmpCorpus = path.join(path.dirname(outCodecPath), "_train_corpus.txt");
  writeFileSync(tmpCorpus, sampleText, "utf8");
  execFileSync(ecdcBin, [
    "train",
    tmpCorpus,
    "-o",
    outCodecPath,
    "--order",
    "2",
    "--max-states",
    "512",
    "--strategy",
    "range",
  ]);
  rmSync(tmpCorpus, { force: true });
}

/**
 * Builds (or reuses cached) deterministic 48-article Wikipedia archive +
 * real `ecdc line-tree` hierarchy + `.ltemb` 3D embeddings + per-node `.ecdc` models.
 * Returns the directory path containing `index.json`, `manifest.json`, `codecs/`,
 * `articles/`, and `tree/`.
 */
export function ensureWikiDemoFixture(): string {
  const manifestPath = path.join(CACHE_ROOT, "tree", "manifest.json");
  const indexPath = path.join(CACHE_ROOT, "index.json");
  const stampPath = path.join(CACHE_ROOT, ".stamp");
  const expectedStamp = createHash("sha256")
    .update(JSON.stringify(TOPICS))
    .digest("hex")
    .slice(0, 16);

  if (
    existsSync(manifestPath) &&
    existsSync(indexPath) &&
    existsSync(stampPath) &&
    readFileSync(stampPath, "utf8").trim() === expectedStamp
  ) {
    return CACHE_ROOT;
  }

  const ecdcBin = findEcdcBinary();
  rmSync(CACHE_ROOT, { recursive: true, force: true });
  const codecsDir = path.join(CACHE_ROOT, "codecs");
  const articlesDir = path.join(CACHE_ROOT, "articles");
  const treeDir = path.join(CACHE_ROOT, "tree");
  const treeModelsDir = path.join(treeDir, "models");
  const treeEmbDir = path.join(treeDir, "embeddings");
  mkdirSync(codecsDir, { recursive: true });
  mkdirSync(articlesDir, { recursive: true });
  mkdirSync(treeModelsDir, { recursive: true });
  mkdirSync(treeEmbDir, { recursive: true });

  // Collect all 48 articles sorted alphabetically by lowercase title (matching deploy.sh)
  const allArticles: Array<{ title: string; slug: string; wikitext: string }> = [];
  for (const topic of TOPICS) {
    for (const art of topic.articles) {
      allArticles.push({
        title: art.title,
        slug: slugify(art.title),
        wikitext: buildWikitext(topic, art),
      });
    }
  }
  allArticles.sort((a, b) => a.title.toLowerCase().localeCompare(b.title.toLowerCase()));

  const codecId = "wiki-demo-o6-range";
  const codecPath = path.join(codecsDir, `${codecId}.ecdc`);
  ensureArchiveCodec(
    ecdcBin,
    codecPath,
    allArticles.map((a) => a.wikitext).join("\n\n"),
  );

  // Encode each article into a real .sfx file and build single-line corpus in identical order
  const indexRows: Array<[string, string, number, number, string]> = [];
  const lineRows: string[] = [];
  let totalSfxBytes = 0;

  for (let i = 0; i < allArticles.length; i++) {
    const art = allArticles[i];
    const prefix = art.slug.slice(0, 2).toLowerCase().padEnd(2, "_");
    const shardDir = path.join(articlesDir, prefix);
    mkdirSync(shardDir, { recursive: true });
    const relPath = `articles/${prefix}/${art.slug}__${1000 + i}.sfx`;
    const sfxFullPath = path.join(CACHE_ROOT, relPath);
    const rawTmp = path.join(CACHE_ROOT, `_raw_${i}.txt`);
    const rawBuf = Buffer.from(art.wikitext, "utf8");
    writeFileSync(rawTmp, rawBuf);
    const encTmp = path.join(CACHE_ROOT, `_enc_${i}.bin`);
    execFileSync(ecdcBin, ["encode", "--codec", codecPath, rawTmp, "-o", encTmp], {
      cwd: CACHE_ROOT,
    });
    const header = Buffer.from(
      `#!/usr/bin/env -S ecdc decode --skip-shebang --codec codecs/${codecId}.ecdc\n`,
      "utf8",
    );
    writeFileSync(sfxFullPath, Buffer.concat([header, readFileSync(encTmp)]));
    rmSync(rawTmp, { force: true });
    rmSync(encTmp, { force: true });

    const sfxSize = statSync(sfxFullPath).size;
    totalSfxBytes += sfxSize;
    indexRows.push([art.title, relPath, rawBuf.length, sfxSize, codecId]);

    const cleanLine = `${art.title}\t${art.wikitext.replace(/[\r\n\t]+/g, " ").trim()}`;
    lineRows.push(cleanLine);
  }

  writeFileSync(indexPath, JSON.stringify(indexRows), "utf8");
  const redirects: Record<string, string> = {
    "Shannon entropy": "Information theory",
    "mRNA": "Messenger RNA",
    "CMB": "Cosmic microwave background",
    "PCR": "Polymerase chain reaction",
    "Octavian": "Augustus",
  };
  writeFileSync(path.join(CACHE_ROOT, "redirects.json"), JSON.stringify(redirects), "utf8");
  writeFileSync(
    path.join(CACHE_ROOT, "manifest.json"),
    JSON.stringify(
      {
        files_written: indexRows.length,
        total_sfx_bytes: totalSfxBytes,
        codecs: [codecId],
        codec_files: { [codecId]: `codecs/${codecId}.ecdc` },
        codec_aliases: {},
        redirects_file: "redirects.json",
      },
      null,
      2,
    ),
    "utf8",
  );

  // Build real Line-Tree + .ltmap + per-node .ecdc models + .ltemb 3D embeddings
  const linesFile = path.join(CACHE_ROOT, "_wiki_lines.txt");
  const idxFile = path.join(CACHE_ROOT, "_wiki_lines.ltidx");
  writeFileSync(linesFile, lineRows.join("\n") + "\n", "utf8");

  execFileSync(ecdcBin, ["line-tree", "index", linesFile, "-o", idxFile]);
  execFileSync(ecdcBin, [
    "line-tree",
    "build",
    linesFile,
    "--index",
    idxFile,
    "-o",
    path.join(treeDir, "tree.ltree.json"),
    "--map-out",
    path.join(treeDir, "tree.ltmap"),
    "--models-dir",
    treeModelsDir,
    "--embeddings-out",
    path.join(treeEmbDir, "leaves.ltemb"),
    "--extractor",
    "unicode-word",
    "--order",
    "2",
    "--max-states",
    "256",
    "--min-leaf-records",
    "4",
    "--min-leaf-bytes",
    "1024",
    "--target-nodes",
    "11",
    "--seed",
    "42",
  ]);

  rmSync(linesFile, { force: true });
  rmSync(idxFile, { force: true });

  const models: Record<string, string> = {};
  for (const fn of readdirSync(treeModelsDir).sort()) {
    if (fn.startsWith("node-") && fn.endsWith(".ecdc")) {
      const nid = fn.slice("node-".length, -".ecdc".length);
      models[nid] = `models/${fn}`;
    }
  }

  writeFileSync(
    manifestPath,
    JSON.stringify(
      {
        version: 2,
        kind: "wiki-tree-overlay",
        name: "Wikipedia Demo Entropy Tree (48 Articles · 4 Domains)",
        description: "48 Wikipedia articles across Information Theory, Astrophysics, Classical Rome, and Molecular Biology",
        article_count: indexRows.length,
        tree: "tree.ltree.json",
        map: "tree.ltmap",
        article_index: "../index.json",
        embeddings: ["embeddings/leaves.ltemb"],
        models,
      },
      null,
      2,
    ),
    "utf8",
  );

  writeFileSync(stampPath, expectedStamp, "utf8");
  return CACHE_ROOT;
}
