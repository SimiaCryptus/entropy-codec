// Curated 6-language training corpora and strictly held-out test samples
// for benchmarking entropy-codec bit-length histogram language detection.

export const LANGUAGES = [
  { code: "en", name: "English", accent: "#38bdf8" },
  { code: "es", name: "Spanish", accent: "#34d399" },
  { code: "fr", name: "French", accent: "#818cf8" },
  { code: "de", name: "German", accent: "#fbbf24" },
  { code: "it", name: "Italian", accent: "#f472b6" },
  { code: "pt", name: "Portuguese", accent: "#fb923c" },
];

export const TRAIN_CORPORA = {
  en: `
Information theory provides a rigorous mathematical framework for quantifying the statistical structure of natural language. When a prefix-free code is constructed from an empirical n-gram Markov model, common character transitions receive short codewords while surprising or rare transitions require longer bit sequences. Because every human language exhibits distinctive letter frequencies, digram affinities, morphological suffixes, and syntactic rhythms, a codec trained on English text compresses unseen English sentences efficiently.

Throughout modern computing, engineers rely on probabilistic language models for compression, indexing, search, and classification. Consider how frequently English prose uses articles such as the, a, and an, prepositions like of, in, to, for, with, and on, and common endings including -tion, -ing, -ment, -ness, and -ed. Consonant clusters such as th, ch, sh, wh, and gh appear constantly in everyday writing, while vowel combinations like ea, ou, ai, and oo shape the cadence of paragraphs.

During the twentieth century, Claude Shannon demonstrated that the entropy rate of printed English decreases steadily as the context window grows from single characters to bigrams, trigrams, and longer histories. A zero-order model knows only that the letter e and the space character occur frequently, whereas a first-order or second-order model predicts that the letter q is almost always followed by u, that t followed by h strongly anticipates e or a, and that word boundaries follow predictable patterns.

Practical systems often need fast, lightweight language identification without heavy neural networks or massive vocabulary tables. By training compact Markov codecs for each candidate language and measuring the resulting encoded token bit-length distribution, we can classify incoming documents directly from their average codeword length and tail behavior. Short codewords dominate when the model matches the source language, while mismatched languages produce a noticeable rightward shift in the bit-length histogram.

In distributed storage and database engines, the same principles support order-preserving compression and streaming analytics. When an algorithm evaluates thousands of short messages per second, having a deterministic, zero-dependency binary codec with predictable memory usage and transparent information-theoretic diagnostics becomes a major engineering advantage. Even modest training corpora of a few kilobytes capture enough orthographic regularity to separate closely related languages reliably.
`.trim(),

  es: `
La teoria de la informacion ofrece un marco matematico riguroso para medir la estructura estadistica del lenguaje natural. Cuando se construye un codigo libre de prefijos a partir de un modelo de Markov de n-gramas, las transiciones frecuentes entre caracteres reciben palabras codigo cortas mientras que las secuencias poco habituales necesitan mas bits. Cada idioma humano presenta frecuencias de letras, bigramas, terminaciones morfologicas y ritmos sintacticos caracteristicos que permiten comprimir textos nuevos del mismo idioma con gran eficacia.

En la informatica moderna, los ingenieros utilizan modelos probabilisticos del lenguaje para la compresion, la indexacion, la busqueda y la clasificacion automatica. En la prosa en espanol abundan articulos como el, la, los, las, un y una, preposiciones como de, en, por, para, con y sobre, asi como terminaciones muy frecuentes como -cion, -mente, -ado, -ido, -ando y -iendo. Combinaciones de letras como qu, ch, ll, rr, ue, ie y ia aparecen constantemente en articulos, libros y conversaciones cotidianas.

Durante el siglo veinte, los investigadores de las comunicaciones demostraron que la entropia condicional de un texto disminuye de manera notable cuando el modelo aprovecha el contexto de los caracteres anteriores. Un modelo de orden cero solo reconoce que las vocales a, e y o son muy comunes, pero un modelo de primer o segundo orden predice con mucha precision que despues de la letra q aparece la u, que despues de los prefijos des- o con- siguen ciertas consonantes y que las palabras terminan a menudo en s, n, r, l o d.

Los sistemas practicos necesitan identificar idiomas con rapidez y sin depender de redes neuronales pesadas ni diccionarios enormes. Al entrenar codecs de Markov compactos para cada idioma candidato y analizar el histograma de longitudes de bits de los simbolos codificados, es posible determinar el idioma de un documento nuevo segun su longitud media de codigo. Cuando el modelo coincide con el idioma original, predominan las palabras cortas; cuando no coincide, la distribucion se desplaza claramente hacia la derecha.

En bibliotecas digitales, motores de busqueda y plataformas de mensajeria global, estas tecnicas permiten clasificar miles de fragmentos breves por segundo con un consumo minimo de memoria. Incluso con corpus de entrenamiento relativamente pequenos de unos pocos kilobytes, la regularidad ortografica del espanol resulta suficiente para distinguirlo con seguridad frente a otras lenguas romances cercanas.
`.trim(),

  fr: `
La theorie de l'information fournit un cadre mathematique rigoureux pour quantifier la structure statistique des langues naturelles. Lorsqu'un code sans prefixe est construit a partir d'un modele de Markov a n-grammes, les transitions frequentes entre caracteres recoivent des mots de code courts tandis que les sequences rares exigent davantage de bits. Comme chaque langue possede des frequences de lettres, des digrammes, des suffixes morphologiques et des rythmes syntaxiques propres, un codec entraine sur le francais compresse efficacement des phrases inedites.

Dans l'informatique contemporaine, les ingenieurs s'appuient sur des modeles probabilistes pour la compression, l'indexation, la recherche et la classification de documents. La prose francaise emploie constamment des articles tels que le, la, les, un, une, des et du, des prepositions comme de, dans, pour, avec, sur et par, ainsi que des terminaisons caracteristiques comme -tion, -ment, -eur, -euse, -ique et -aient. Les groupes de lettres tels que ou, eau, aux, qu, ch, ph, ent et ons structurent la cadence naturelle des paragraphes.

Au cours du vingtieme siecle, les travaux fondateurs sur l'entropie ont montre que la previsibilite d'un texte augmente fortement lorsque la fenetre de contexte passe des caracteres isoles aux bigrammes et aux trigrammes. Un modele d'ordre zero sait seulement que la lettre e et l'espace reviennent tres souvent, alors qu'un modele d'ordre un ou deux anticipe que la lettre q precede presque toujours u, que les suites comme les, des, que et pour dominent et que de nombreux mots se terminent par e, s, t ou r.

Les applications reelles recherchent souvent une detection de langue rapide et legere sans mobiliser de reseaux neuronaux couteux ni de gigantesques tables lexicales. En entrainant des codecs de Markov compacts pour chaque langue candidate puis en examinant la distribution des longueurs de bits des jetons encodes, on identifie directement la langue d'un extrait a partir du nombre moyen de bits par symbole. Un modele adapte concentre l'histogramme a gauche, tandis qu'un modele etranger produit une longue traine vers la droite.

Dans les moteurs de recherche, les archives numeriques et les pipelines de traitement de flux, cette approche deterministe offre une empreinte memoire reduite et une transparence totale. Meme un corpus d'entrainement modeste de quelques kilooctets suffit a capturer les regularites orthographiques du francais et a le separer nettement des langues voisines.
`.trim(),

  de: `
Die Informationstheorie liefert einen strengen mathematischen Rahmen zur Messung der statistischen Struktur natuerlicher Sprache. Wenn ein praefixfreier Code aus einem empirischen n-Gramm-Markov-Modell aufgebaut wird, erhalten haeufige Zeichenuebergaenge kurze Codewoerter, waehrend seltene Kombinationen laengere Bitfolgen benoetigen. Da jede menschliche Sprache eigene Buchstabenhaeufigkeiten, Bigramme, Wortendungen und syntaktische Muster besitzt, komprimiert ein auf Deutsch trainierter Codec neue deutsche Saetze besonders wirksam.

In der modernen Informatik nutzen Entwickler probabilistische Sprachmodelle fuer Kompression, Indexierung, Suche und automatische Klassifikation. In deutschen Texten treten Artikel wie der, die, das, ein, eine und den, Praepositionen wie von, mit, fuer, auf, aus, bei und ueber sowie typische Endungen wie -ung, -heit, -keit, -lich, -isch und -sch sehr haeufig auf. Charakteristische Buchstabenfolgen wie sch, ch, ck, ei, ie, au, eu, tz und pf praegen das Schriftbild ebenso wie die konsequente Grossschreibung aller Substantive.

Im zwanzigsten Jahrhundert zeigten grundlegende Arbeiten zur Entropie, dass die bedingte Unsicherheit eines Textes deutlich sinkt, sobald das Modell den Kontext vorheriger Zeichen beruecksichtigt. Ein Modell nullter Ordnung weiss lediglich, dass e, n, i, r und s besonders oft vorkommen, waehrend ein Modell erster oder zweiter Ordnung erkennt, dass auf s und c haeufig ein h folgt, dass Wortenden oft auf -en, -er oder -te schliessen und dass zusammengesetzte Hauptwoerter typische Fugenlaute enthalten.

Praktische Systeme benoetigen haeufig eine schnelle, leichtgewichtige Spracherkennung ohne schwere neuronale Netze oder riesige Woerterbuecher. Indem man kompakte Markov-Codecs fuer jede Kandidatensprache trainiert und die Verteilung der Bitlaengen der kodierten Symbole auswertet, laesst sich die Sprache eines Dokuments direkt ueber die mittlere Bitlaenge pro Zeichen bestimmen. Passt das Modell zur Sprache, liegen fast alle Symbole im linken Bereich des Histogramms; bei fremden Sprachen verschiebt sich die Verteilung sichtbar nach rechts.

In Suchmaschinen, Datenbanken und Streaming-Diensten ermoeglicht dieses deterministische Verfahren die Verarbeitung tausender Kurznachrichten pro Sekunde bei minimalem Speicherbedarf. Bereits ein ueberschaubarer Trainingskorpus von wenigen Kilobyte reicht aus, um die orthographischen Eigenheiten des Deutschen zuverlaessig abzubilden.
`.trim(),

  it: `
La teoria dell'informazione fornisce un quadro matematico rigoroso per quantificare la struttura statistica del linguaggio naturale. Quando si costruisce un codice libero da prefissi a partire da un modello di Markov a n-grammi, le transizioni frequenti tra caratteri ricevono parole di codice brevi mentre le sequenze rare richiedono piu bit. Poiche ogni lingua umana presenta frequenze di lettere, digrammi, suffissi morfologici e ritmi sintattici distintivi, un codec addestrato sull'italiano comprime efficacemente testi italiani mai visti prima.

Nell'informatica moderna, gli ingegneri impiegano modelli probabilistici del linguaggio per la compressione, l'indicizzazione, la ricerca e la classificazione automatica. Nella prosa italiana ricorrono continuamente articoli come il, lo, la, gli, le, un e una, preposizioni articolate come del, della, nel, nella, sul, con e per, oltre a terminazioni tipiche come -zione, -mente, -ato, -ito, -are, -ere e -ire. Le consonanti doppie come tt, ll, ss, nn, cc e pp insieme ai gruppi gl, gn, ch, gh e sc conferiscono all'italiano una firma statistica inconfondibile.

Nel corso del ventesimo secolo, gli studi sull'entropia hanno dimostrato che la prevedibilita di un testo cresce sensibilmente man mano che la finestra di contesto si estende dai singoli caratteri ai bigrammi e ai trigrammi. Un modello di ordine zero conosce soltanto l'alta frequenza delle vocali a, e, i e o, mentre un modello di primo o secondo ordine prevede con accuratezza che quasi tutte le parole terminano con una vocale, che dopo la q segue sempre la u e che combinazioni come che, chi, per e con si ripetono costantemente.

I sistemi pratici richiedono spesso un riconoscimento linguistico rapido e leggero senza ricorrere a reti neurali pesanti o enormi dizionari. Addestrando codec di Markov compatti per ciascuna lingua candidata e osservando l'istogramma delle lunghezze in bit dei simboli codificati, possiamo classificare nuovi documenti direttamente dalla lunghezza media per carattere. Quando il modello corrisponde alla lingua del testo, l'istogramma si concentra a sinistra; con una lingua diversa, la curva si sposta verso destra con una coda piu lunga.

Nei motori di ricerca, negli archivi digitali e nelle piattaforme di analisi in tempo reale, questo approccio deterministico garantisce un ingombro di memoria ridotto e una diagnostica trasparente. Anche un corpus di addestramento contenuto di pochi kilobyte basta per catturare le regolarita ortografiche dell'italiano e separarlo dalle altre lingue europee.
`.trim(),

  pt: `
A teoria da informacao oferece um arcabouco matematico rigoroso para quantificar a estrutura estatistica da linguagem natural. Quando um codigo livre de prefixos e construido a partir de um modelo de Markov de n-gramas, as transicoes mais frequentes entre caracteres recebem palavras de codigo curtas enquanto sequencias raras exigem mais bits. Como cada idioma humano possui frequencias de letras, bigramas, sufixos morfologicos e ritmos sintaticos proprios, um codec treinado em portugues comprime textos inedito com elevada eficiencia.

Na computacao moderna, engenheiros utilizam modelos probabilisticos da linguagem para compressao, indexacao, busca e classificacao automatica. Na prosa em portugues aparecem constantemente artigos como o, a, os, as, um e uma, preposicoes e contracoes como de, do, da, dos, das, em, no, na, para, por e com, alem de terminacoes caracteristicas como -cao, -mente, -ado, -ido, -ando, -endo e -agem. Sequencias de letras como nh, lh, ch, qu, ao, oe, ei, ou e ss formam um padrao estatistico muito proprio ao longo dos paragrafos.

Durante o seculo vinte, estudos classicos sobre entropia mostraram que a incerteza condicional de um texto diminui de forma expressiva quando o modelo considera o contexto dos caracteres anteriores. Um modelo de ordem zero sabe apenas que as vogais a, e e o ocorrem com grande frequencia, enquanto um modelo de primeira ou segunda ordem preve que apos a letra q vem sempre u, que grupos como que, nao, sao, para e com surgem a todo momento e que muitos substantivos e verbos terminam em a, o, e, s, m ou r.

Sistemas praticos frequentemente precisam de deteccao de idioma rapida e leve, sem depender de redes neurais volumosas nem de vocabularios gigantescos. Ao treinar codecs de Markov compactos para cada idioma candidato e analisar o histograma de comprimentos em bits dos simbolos codificados, podemos identificar o idioma de qualquer documento pela media de bits por caractere. Quando o modelo corresponde ao idioma do texto, o histograma se concentra a esquerda; quando diverge, desloca-se claramente para a direita.

Em mecanismos de busca, bancos de dados e plataformas de mensagens em larga escala, essa abordagem deterministica oferece baixo consumo de memoria e resultados transparentes. Mesmo um corpus de treinamento modesto de poucos kilobytes captura regularidades ortograficas suficientes para distinguir o portugues das linguas vizinhas.
`.trim(),
};

// Strictly held-out test samples (never present in TRAIN_CORPORA).
// 5 samples per language = 30 test documents spanning short phrases to multi-sentence passages.
export const TEST_SAMPLES = [
  // English
  {
    id: "en-1",
    lang: "en",
    lengthClass: "short",
    text: "The weather forecast calls for heavy rain and strong winds tomorrow afternoon.",
  },
  {
    id: "en-2",
    lang: "en",
    lengthClass: "medium",
    text: "Software engineers debug performance bottlenecks by profiling memory allocations, inspecting flame graphs, and verifying latency distributions under realistic workloads.",
  },
  {
    id: "en-3",
    lang: "en",
    lengthClass: "short",
    text: "Please check the flight schedule before leaving for the airport.",
  },
  {
    id: "en-4",
    lang: "en",
    lengthClass: "medium",
    text: "Astronomers observed a distant exoplanet orbiting within the habitable zone of a quiet red dwarf star roughly forty light years away from Earth.",
  },
  {
    id: "en-5",
    lang: "en",
    lengthClass: "long",
    text: "Coffee beans roasted at higher temperatures develop bold smoky flavors with lower acidity, whereas lighter roasts preserve delicate floral notes and bright citrus aromas from the original harvest region.",
  },

  // Spanish
  {
    id: "es-1",
    lang: "es",
    lengthClass: "short",
    text: "El pronostico del tiempo anuncia lluvias intensas y vientos fuertes para manana por la tarde.",
  },
  {
    id: "es-2",
    lang: "es",
    lengthClass: "medium",
    text: "Los arquitectos disenaron un puente peatonal que cruza el rio principal y conecta los barrios historicos con el nuevo parque municipal.",
  },
  {
    id: "es-3",
    lang: "es",
    lengthClass: "short",
    text: "Por favor revisa el horario del tren antes de salir hacia la estacion.",
  },
  {
    id: "es-4",
    lang: "es",
    lengthClass: "medium",
    text: "Los astronomos descubrieron un planeta lejano que gira alrededor de una estrella enana roja a unos cuarenta anos luz de distancia.",
  },
  {
    id: "es-5",
    lang: "es",
    lengthClass: "long",
    text: "La cocina mediterranea combina aceite de oliva, verduras frescas, legumbres y pescados de temporada para lograr platos equilibrados, saludables y llenos de sabor durante todo el ano.",
  },

  // French
  {
    id: "fr-1",
    lang: "fr",
    lengthClass: "short",
    text: "Les previsions meteorologiques annoncent de fortes pluies et des rafales de vent demain apres-midi.",
  },
  {
    id: "fr-2",
    lang: "fr",
    lengthClass: "medium",
    text: "Les architectes ont concu une passerelle pietonne qui traverse le fleuve et relie les quartiers anciens au nouveau jardin botanique.",
  },
  {
    id: "fr-3",
    lang: "fr",
    lengthClass: "short",
    text: "Veuillez verifier l'horaire du train avant de partir pour la gare.",
  },
  {
    id: "fr-4",
    lang: "fr",
    lengthClass: "medium",
    text: "Les astronomes ont observe une exoplanete lointaine en orbite autour d'une petite etoile rouge situee a une quarantaine d'annees-lumiere.",
  },
  {
    id: "fr-5",
    lang: "fr",
    lengthClass: "long",
    text: "Les boulangeries artisanales preparent la pate des l'aube avec de la farine moulue sur pierre, du levain naturel et une fermentation lente qui donne a la croute tout son parfum.",
  },

  // German
  {
    id: "de-1",
    lang: "de",
    lengthClass: "short",
    text: "Der Wetterbericht kuendigt fuer morgen Nachmittag kraeftigen Regen und starke Windboeen an.",
  },
  {
    id: "de-2",
    lang: "de",
    lengthClass: "medium",
    text: "Die Ingenieure untersuchten die Leistungsengpaesse der Anwendung, analysierten den Speicherverbrauch und prueften die Antwortzeiten unter realistischer Last.",
  },
  {
    id: "de-3",
    lang: "de",
    lengthClass: "short",
    text: "Bitte pruefen Sie den Fahrplan des Zuges vor der Abfahrt zum Bahnhof.",
  },
  {
    id: "de-4",
    lang: "de",
    lengthClass: "medium",
    text: "Die Astronomen beobachteten einen fernen Exoplaneten in der bewohnbaren Zone eines ruhigen roten Zwergsterns rund vierzig Lichtjahre von der Erde entfernt.",
  },
  {
    id: "de-5",
    lang: "de",
    lengthClass: "long",
    text: "In vielen Staedten werden alte Industriegebiete schrittweise in lebendige Wohnviertel mit Radwegen, Werkstaetten, Bibliotheken und schattigen Gruenflaechen umgewandelt.",
  },

  // Italian
  {
    id: "it-1",
    lang: "it",
    lengthClass: "short",
    text: "Le previsioni del tempo annunciano piogge intense e forti raffiche di vento per domani pomeriggio.",
  },
  {
    id: "it-2",
    lang: "it",
    lengthClass: "medium",
    text: "Gli architetti hanno progettato una passerella pedonale che attraversa il fiume e collega il centro storico con il nuovo giardino pubblico.",
  },
  {
    id: "it-3",
    lang: "it",
    lengthClass: "short",
    text: "Controlla gli orari del treno prima di partire verso la stazione centrale.",
  },
  {
    id: "it-4",
    lang: "it",
    lengthClass: "medium",
    text: "Gli astronomi hanno individuato un pianeta lontano che ruota intorno a una piccola stella rossa a circa quaranta anni luce dalla Terra.",
  },
  {
    id: "it-5",
    lang: "it",
    lengthClass: "long",
    text: "Le botteghe artigiane preparano il pane ogni mattina con farina macinata a pietra, lievito madre e una lunga maturazione che rende la crosta croccante e profumata.",
  },

  // Portuguese
  {
    id: "pt-1",
    lang: "pt",
    lengthClass: "short",
    text: "A previsao do tempo indica chuvas fortes e rajadas de vento para amanha a tarde.",
  },
  {
    id: "pt-2",
    lang: "pt",
    lengthClass: "medium",
    text: "Os engenheiros investigaram os gargalos de desempenho do sistema, mediram o consumo de memoria e verificaram a latencia sob carga realista.",
  },
  {
    id: "pt-3",
    lang: "pt",
    lengthClass: "short",
    text: "Por favor confira o horario do trem antes de sair para a estacao.",
  },
  {
    id: "pt-4",
    lang: "pt",
    lengthClass: "medium",
    text: "Os astronomos observaram um exoplaneta distante em orbita na zona habitavel de uma estrela ana vermelha a cerca de quarenta anos-luz da Terra.",
  },
  {
    id: "pt-5",
    lang: "pt",
    lengthClass: "long",
    text: "Os produtores de cafe colhem os graos maduros nas montanhas, realizam a secagem lenta ao sol e preservam notas adocicadas de chocolate e frutas citricas na xicara.",
  },
];
