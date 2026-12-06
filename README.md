# SPJ: Projektová práca

**Detekcia potravinových rizík (SemEval-2025 Task 9)**  
Nikita Suhak, Denys Klym

## Spustenie na Windows

Rozbaľte celý ZIP. V PyCharme vyberte **File → Open** a otvorte priečinok
`SPJ_Project`, v ktorom vidíte `requirements.txt` a `data.py`.
V spodnej časti PyCharmu otvorte **Terminal** (PowerShell).
Použite **Python 3.12 (64-bit)**. Ak príkaz `py -3.12 --version` hlási,
že túto verziu nemáte, nainštalujte ju a otvorte nový terminál.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe data.py
```

Audit má vypísať počty **5 082 / 565 / 997** (tréning, validácia, test).
Pri prvom samostatnom spustení odporúčame experiment. Výstup s príponou
`_local.json` sa uloží vedľa priloženého výsledku, takže ten zostane zachovaný.

```powershell
.\.venv\Scripts\python.exe experiment.py --evaluate-test --output output/experiment_local.json
.\.venv\Scripts\python.exe tfidf_lr.py --split both --output output/tfidf_lr_local.json
```

Druhý príkaz trénuje aj klasifikátor pre 1 022 konkrétnych produktov, preto pri
riadku `Training product` môže dlhšie nevypísať nový riadok. Ak chcete spúšťať
projekt tlačidlom **Run** v PyCharme, nastavte v **Settings → Project → Python
Interpreter** interpreter `.venv\Scripts\python.exe` a argumenty príslušného
skriptu zadajte v konfigurácii spustenia.

<details>
<summary>Linux a macOS</summary>

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python data.py
.venv/bin/python experiment.py --evaluate-test --output output/experiment_local.json
.venv/bin/python tfidf_lr.py --split both --output output/tfidf_lr_local.json
```

</details>

## 1. etapa: úloha, dáta a východiskové metódy

Projekt vychádza z [oficiálneho zadania SemEval-2025 Task 9][task]. Vstupom je
anglická správa o stiahnutí potraviny z trhu. Automatické roztriedenie takýchto
správ pomáha pri ich vyhľadávaní a spracovaní. Cieľom je predpovedať všeobecné
kategórie aj podrobné označenia:

| Úloha | Predikcie | Príklad |
|---|---|---|
| ST1: kategórie | `hazard-category`, `product-category` | biologické riziko, mäso a mliečne výrobky |
| ST2: konkrétne označenia | `hazard`, `product` | *Salmonella*, kuracie mäso |

Použili sme [oficiálne delenie dát][data]: 5 082 tréningových, 565 validačných a
997 testovacích záznamov. Väčšina behov používa pole `title`. Prístup k poľu
`text` skúmame ako samostatný variant v 2. etape. Rozšírený [archív
Zenodo][zenodo] zahŕňa aj prípady z validácie a testu; slúži iba na audit,
tréningové dáta nerozširuje. Audit kontroluje aj zhodu vstupov v označených
a neoznačených verziách súborov.

Skóre pre ST1 aj ST2 je aritmetický priemer dvoch macro F1: F1 rizika cez
celý split a F1 produktu len na záznamoch, pri ktorých bol správne určený
príslušný štítok rizika. Macro F1 dáva každej triede rovnakú váhu. Tréningové
dáta používame na učenie, validáciu na výber nastavení a test na konečné
vyhodnotenie. Skóre na internom delení z notebookov sa s oficiálnym testom
nemieša.

- **TF-IDF + logistická regresia:** znakové n-gramy dĺžky 2 až 5 z názvu
  správy, štyri samostatné klasifikátory. Pri klasifikátore pre konkrétne
  produkty používame pamäťovo úspornejší L-BFGS s rovnakou stratovou funkciou.
- **BERT:** samostatné doladenie [`bert-base-uncased`][bert] pre každý zo
  štyroch štítkov, po 3 epochy s dávkou 8. Beh na GPU v Colabe je doložený
  [snímkom výstupu](docs/BERT_Colab_vysledok.png); strojovo čitateľné predikcie
  z tohto behu v balíku nemáme.
- **CICLe:** konformná predikcia vytvorí kandidátov, jazykový model dostane
  podobné tréningové príklady a vyberie jeden prípustný štítok. [Publikovaný
  postup CICLe][cicle] a notebook organizátorov slúžia ako východisko.
  Notebook používa Llama 3.1 8B pre ST1. Náš beh používa SmolLM2-135M-Instruct
  (Q4_K_M) a rozširuje postup na ST2; zachováva zriedkavé triedy pri delení
  tréningu a pri detailných štítkoch obmedzuje zoznam kandidátov na osem.
  Ak odpoveď LLM parser nevie priradiť k prípustnému štítku, použijeme prvého
  kandidáta. Variant bez LLM vyberá tohto kandidáta priamo.

Pôvodný prototyp predpovedal iba kategórie ST1. Na teste dosiahol **0,6295**.
V tabuľke zostáva ako samostatný historický výsledok; na porovnanie oboch
úloh sme pripravili samostatnú reprodukciu TF-IDF.

## 2. etapa: experimenty a výsledky

Prvá otázka je, či pomáha pridať plný text k názvu. Druhá otázka je, či
pravdepodobnosti kategórií ST1 pomáhajú vyberať konkrétne štítky ST2.
Na tréningu sa pre každý vstup vytvorí slovný TF-IDF (unigramy a bigramy)
a štyri klasifikátory SGD s logistickou stratou. Pre každý konkrétny štítok
odhadneme rozdelenie jeho nadradených kategórií z tréningu. Pri predikcii
pripočítame k logaritmu pravdepodobnosti konkrétneho štítku vážený logaritmus
jeho podpory z kategórií. Váha 0 prepojenie vypína; predikcie ST1 sa váhou
nemenia.

Na validácii sme skombinovali dva vstupy a päť váh. V tabuľke je **ST2**;
ST1 je pre všetky váhy pri názve **0,5804**, pri názve s plným textom **0,5621**.

| Vstup / váha | 0 | 0,25 | 0,5 | 1 | 2 |
|---|---:|---:|---:|---:|---:|
| Iba názov | 0,2640 | 0,2726 | 0,2704 | 0,2850 | **0,2858** |
| Názov a plný text | 0,2258 | 0,2390 | 0,2462 | 0,2564 | 0,2535 |

Pri každej z testovaných váh vyšiel názov lepšie než názov s plným textom.
Pri samotnom názve sa ST2 zvýšilo z 0,2640 na 0,2858 po zapnutí prepojenia
s váhou 2. Podľa priemeru ST1 a ST2 na validácii bol víťaz **názov, váha 2**.
Na teste sa hodnotil iba tento variant. Prínos samotnej váhy je preto
izolovaný na validácii, kým test porovnáva celé riešenia.

### Porovnanie na oficiálnom teste (997 záznamov)

| Metóda | ST1 | ST2 |
|---|---:|---:|
| Pôvodný prototyp (iba ST1) | 0,6295 | — |
| Naša reprodukcia TF-IDF + logistickej regresie | 0,4829 | 0,1295 |
| Náš BERT | **0,6556** | 0,1443 |
| CICLe bez LLM (diagnostika) | 0,4740 | 0,2461 |
| CICLe so SmolLM2 (Q4_K_M) | 0,4515 | 0,2334 |
| Vlastný experiment: názov, váha 2 | 0,5640 | **0,2728** |
| TF-IDF + logistická regresia (článok) | 0,4980 | 0,1830 |
| BERT (článok) | 0,6670 | 0,1650 |

Publikované čísla sú v [tabuľkách 2 a 3 článku organizátorov][paper].
Článok v týchto tabuľkách neuvádza testové skóre pre východiskové CICLe.
Pomlčka pri pôvodnom prototype znamená, že ST2 sa nepredpovedalo.

### Záver a obmedzenia

BERT dosiahol najlepšie ST1 z našich behov a vlastný experiment najlepšie
ST2. Experiment prekonal našu reprodukciu TF-IDF o 0,0810 v ST1 a 0,1434
v ST2 (rozdiely z nezaokrúhlených výsledkov). V ST2 prekonal aj oba
publikované baseline modely z tabuľky; toto porovnanie sa nevzťahuje na
víťazné systémy súťaže.

SmolLM2 znížil skóre oproti výberu prvého kandidáta o 0,0225 v ST1 a
0,0127 v ST2. V 2 875 z 3 988 volaní (72,1 %) parser nenašiel prípustnú
odpoveď a rozhodol prvý kandidát. Ide o zistenie pre zvolený model,
kvantizáciu a formát promptu. Dopad Llama 3.1 sme netestovali.

Zriedkavé triedy sa učia z mála príkladov; niektoré testovacie štítky
chýbajú v tréningu úplne. Uzavretý klasifikátor ich nedokáže predpovedať.
Záver o plnom texte platí pre naše príznaky a nastavenia. Ako ďalší krok
má zmysel overiť výber odpovede LLM obmedzený na ponúknuté štítky alebo
podrobnejšie analyzovať chyby pri zriedkavých produktoch.

## Reprodukovateľnosť a súbory

| Súbor alebo adresár | Účel |
|---|---|
| `data.py`, `evaluate.py` | Načítanie dát, kontrolné súčty, výpočet skóre a export. |
| `tfidf_lr.py`, `bert.py`, `cicle.py` | Východiskové metódy a adaptácia CICLe. |
| `experiment.py` | Desať validačných konfigurácií; testuje sa víťaz. |
| `datasets/` | Oficiálne rozdelenie, neoznačené CSV a archív Zenodo pre audit. |
| `output/` | Audit, TF-IDF, experiment, CICLe bez LLM a plný CICLe so SmolLM2. |
| `reproduce/` | Príprava a spustenie konkrétneho testu CICLe so SmolLM2. |
| `docs/` | Prezentácia, doklad k behu BERT a [príloha o AI](docs/POUZITIE_AI.md). |

Pri použití vlastného CSV stačí stĺpec `title`. Bez pravdivých štítkov
dostanete predikcie bez skóre, napríklad pomocou `python tfidf_lr.py --input
datasets/incidents_test_unlabeled.csv`. ID je jedinečné v rámci jedného
splitu. Pri porovnávaní viacerých splitov párujte podľa dvojice (split, ID).

### BERT na GPU a diagnostika CICLe

Pre BERT použite [PyTorch pre svoje zariadenie][pytorch] a
`transformers==4.57.6`.


```powershell
python bert.py --split test --device cuda --output output/bert_test.json
python cicle.py --candidate-only --split test --output output/cicle_candidate_local.json
```

### Presná konfigurácia behu CICLe so SmolLM2

Tento beh používa [llama.cpp b13026][llamacpp] s CPU a [GGUF váhy
SmolLM2 Q4_K_M v uvedenej revízii][gguf]. Stiahnite konkrétny súbor
`SmolLM2-135M-Instruct-Q4_K_M.gguf` a uložte ho v koreni ako
`smol-q4.gguf`. Kontrolný súčet je v `reproduce/smol.sha256`. Modelové váhy
a binárny server nie sú súčasťou ZIP.

V jednom termináli spustite server (`llama-server` musí byť v ceste, prípadne
použite úplnú cestu k binárnemu súboru):

```text
llama-server --model smol-q4.gguf --alias smollm2-135m --host 127.0.0.1 --port 14877 --n-gpu-layers 0 --threads 9 --threads-batch 9 --parallel 12 --ctx-size 33792 --no-ui
```

V druhom termináli použite Python z virtuálneho prostredia. Na Windows
nahraďte `python` výrazom `.\.venv\Scripts\python.exe`, ak prostredie nie je
aktivované.

```text
python reproduce/make_cicle_plan.py
python reproduce/run_cicle_cpu.py
```

Klient má predvolene 12 paralelných volaní, teplotu 0, seed 42 a najviac 32
nových tokenov na odpoveď. JSONL v `reproduce/` umožňuje pokračovať po
prerušení. Voliteľné `--limit 2` spustí rýchlu skúšku bez výpočtu testového
skóre. Priložený `output/cicle_smollm2_test.json` obsahuje už namerané skóre,
predikcie aj kompletné prompty a odpovede.

## Zdroje

- Randl a kol. (2025): [SemEval-2025 Task 9][paper], sekcia 4 pre metriku a tabuľky 2–3 pre baseline skóre.
- [Oficiálna stránka úlohy][task], [verzia súťažných dát][data] a [archív Zenodo][zenodo]. Organizátori uvádzajú licenciu dát [CC BY-NC-SA 4.0][license].
- Devlin a kol. (2019): [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding][bert].
- Randl a kol. (2024): [CICLe: Conformal In-Context Learning for Largescale Multi-Class Food Risk Classification][cicle].
- Hugging Face: [SmolLM2-135M-Instruct][smol] a [použitá verzia GGUF][gguf].

[task]: https://food-hazard-detection-semeval-2025.github.io/
[paper]: https://aclanthology.org/2025.semeval-1.325/
[data]: https://github.com/food-hazard-detection-semeval-2025/food-hazard-detection-semeval-2025.github.io/tree/3493f252923f6bebb727fc4086b894e807a83489/data
[zenodo]: https://zenodo.org/records/15007331
[license]: https://creativecommons.org/licenses/by-nc-sa/4.0/
[bert]: https://aclanthology.org/N19-1423/
[cicle]: https://aclanthology.org/2024.findings-acl.459/
[smol]: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
[gguf]: https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c
[pytorch]: https://pytorch.org/get-started/locally/
[llamacpp]: https://github.com/ggml-org/llama.cpp/releases/tag/b13026
