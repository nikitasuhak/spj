# Príloha: použitie AI pri projekte SPJ

## Zadanie a rozdelenie práce

**Nikita Suhak.** Vybrali sme tému SemEval-2025 a určili sme, čo má projekt pokryť: predikciu štyroch štítkov, reprodukciu troch východiskových metód, samostatnú experimentálnu etapu a porovnanie s výsledkami organizátorov. Špecifikoval som aj členenie odovzdávky a poradie, v akom majú byť výsledky vysvetlené. V Colabe som spustil plný test BERT a poskytol [snímku výstupu](BERT_Colab_vysledok.png).

**ChatGPT/Codex (použitie pri úlohách Nikitu).** Asistenta som využil pri rešerši, príprave dát, návrhu experimentálnych variantov, implementácii a kontrole vyhodnotenia. Napísal a upravil podstatnú časť kódu použitého pri nových porovnaniach, pripravil Colab notebook a na serveri vykonal test CICLe so SmolLM2. Pomohol tiež spracovať výsledky v prezentácii, správe a pokynoch na spustenie. Konkrétny variant ChatGPT/Codex sa pri všetkých krokoch nezaznamenal.

**Denys Klym.** Venoval som sa najmä prvému funkčnému riešeniu úlohy ST1 (predikcia kategórie rizika a kategórie produktu). V lokálnom prostredí PyCharm na Windows som spúšťal a overoval model založený na TF-IDF a dvoch klasifikátoroch logistickej regresie. Skúšal som nastavenia vektorizácie, vyvažovanie tried a hodnoty parametra `C`; namerané výstupy som priebežne kontroloval a poskytoval na vysvetlenie a zdokumentovanie. Neskôr som vyhodnotil model na oficiálnej validácii a teste.

**ChatGPT (použitie pri úlohách Denysa).** Asistenta som používal na pochopenie zadania SemEval-2025 Task 9, kontrolu štruktúry datasetu, prípravu východiskového Python kódu, návrhy konkrétnych zmien parametrov, vysvetľovanie metrík a riešenie problémov s lokálnym spúšťaním. Pomáhal aj s prípravou textov dokumentácie, technického návodu a odpovedí na otázky pri obhajobe. Návrhy kódu a textu vytvorené asistentom som ďalej používal a upravoval; samotné experimenty som spúšťal lokálne a výsledky som asistenta nechal interpretovať. Presné označenie modelu použitého v každom rozhovore nebolo systematicky zaznamenané.

## Hlavné pokyny pre asistenta a ich výsledky

Nasledujúca tabuľka zhŕňa použité zadania vlastnými slovami. Dlhšie zadanie je rozdelené podľa technického účelu.

| Pokyn | Výsledok v projekte |
|---|---|
| **Pripraviť oficiálne dáta SemEval a pokryť ST1 aj ST2.** Použiť existujúce delenie, kde je dostupné, a pre každú správu predpovedať štyri štítky: kategóriu a konkrétny typ rizika aj kategóriu a konkrétny produkt. Zachovať možnosť predikcie na dátach bez správnych štítkov. | Audit oficiálnych CSV, oddelený tréning, validácia a test; spoločný výstup štyroch predikcií a režim predikcie na vlastnom CSV. |
| **V prvej etape reprodukovať tri východiskové metódy:** TF-IDF s logistickou regresiou, BERT a CICLe. Vyhodnotiť ich metrikou SemEval a naše čísla oddeliť od publikovaných. K správe pripraviť relevantné zdroje. | Implementácie troch prístupov, spoločný výpočet skóre a tabuľka s vlastnými výsledkami a publikovanými skóre. Pri CICLe je zdokumentovaná odlišná konfigurácia LLM a rozšírenie na ST2. |
| **V druhej etape vyskúšať úpravy východiskového riešenia.** Overiť ich experimentálne; najprv ich porovnať s vlastnými predchádzajúcimi výsledkami, potom s publikovanými východiskovými metódami SemEval. Uviesť aj obmedzenia a možnosti ďalšieho zlepšenia. | Dva typy vstupu a päť váh prepojenia kategórií s konkrétnymi štítkami. Konfigurácia bola vybraná na validácii a potom vyhodnotená na oficiálnom teste. |
| **Štruktúru projektu prispôsobiť reprodukcii.** Oddeliť načítanie a prípravu dát, jednotlivé modely, výsledky a dokumentáciu. Používať jasné názvy a stručné komentáre pri logických blokoch; priebeh a výsledky rozdeliť v prezentácii podľa etáp. | Samostatné skripty podľa účelu, adresáre `datasets/`, `output/` a `docs/`, prezentácia oboch etáp a README s postupom spustenia. |

Staršie použitia sú doložené aj v [prílohe so snímkami](POUZITIE_AI_rane_pouzitie.docx).

**Denys Klym.** Táto časť dokumentuje **samostatnú komunikáciu Denysa s ChatGPT**. Zadania v tabuľke sú **stručné parafrázy skutočných otázok a pokynov**, nie doslovný export konverzácie. Ide o podporu pri vývoji klasického klasifikátora ST1; netreba si ju zamieňať s experimentom CICLe/SmolLM2 alebo s implementáciou ST2 opísanou v časti Nikitu.

| Pokyn alebo otázka Denysa pre ChatGPT | Ako bol asistent použitý a čo nasledovalo |
|---|---|
| **Vysvetliť zadanie Food Hazard Detection, súbory CSV a čo má obsahovať prvé MVP.** | Pomoc s interpretáciou zadania SemEval-2025 Task 9, vysvetlením dvoch kategórií ST1 a návrhom jednoduchého riešenia `title → TF-IDF → dve LogisticRegression → dve predikcie`. |
| **Pripraviť jednoduchý spustiteľný baseline a vysvetliť `fit_transform`, `transform`, `fit`, `predict`.** | Asistent navrhol a poskytol počiatočný kód/projekt v Pythone a postup práce; Denys ho lokálne spustil na `train_1.csv`. Pri pôvodnom rozdelení na 4 062/1 020 záznamov dosiahol Hazard Macro F1 **0,4516** a Product Macro F1 **0,3886**. |
| **Pomôcť s inštaláciou Python prostredia, knižníc a chybami pri spustení v PyCharm.** | Vysvetlenie virtuálneho prostredia `.venv`, použitia `py`, inštalácie z `requirements.txt` a spustenia `main.py`. Pri probléme s importom `scikit-learn` pomohol rozlíšiť prerušený beh (`KeyboardInterrupt`) od chyby v algoritme. |
| **Navrhnúť postupné experimenty s TF-IDF a vyhodnotiť ich výstupy.** | Denys samostatne spustil varianty s `ngram_range=(1, 2)`, `sublinear_tf=True` a ich kombináciou. Asistent porovnal namerané Accuracy/Macro F1 a vysvetlil, prečo viac príznakov neznamená automaticky lepší výsledok. |
| **Vyskúšať vyváženie tried a zmeniť parameter `C` v logistickej regresii.** | Asistent vysvetlil `class_weight="balanced"` a regularizáciu, odporučil testy s `C=0.1`, `1.0`, `10.0`. Denys výsledky spúšťal a posielal na porovnanie; zvolená konfigurácia pre ST1 používa **Hazard `C=1.0` a Product `C=10.0`**, obe s vyvažovaním tried. |
| **Doplniť a skontrolovať funkciu pre hodnotenie SemEval ST1.** | Asistent pomohol pripraviť a overiť výpočet: priemer Hazard Macro F1 a Product Macro F1 len na záznamoch so správne určenou kategóriou rizika. Na vlastnej validácii vyšiel ST1 **0,5623**. |
| **Prejsť z vlastného rozdelenia na oficiálny Train/Validation/Test a interpretovať výsledky.** | Asistent navrhol zmeny `main.py` a vysvetlil, prečo sa nemajú priamo porovnávať skóre z odlišných dátových rozdelení. Denys spustil model na oficiálnych dátach: na validácii ST1 **0,6648** (5 082 tréningových/565 validačných záznamov) a na teste ST1 **0,6295** (997 záznamov). |
| **Spracovať výsledky do dokumentácie a pripraviť vysvetlenie na prezentáciu.** | ChatGPT poskytol návrhy slovensky písaných častí o metóde, experimentoch, metrikách a záveroch; vytvoril tiež technický návod vo formáte PDF, vysvetlil kód a pripravil odpovede na otázky o parametri `C`, voľbe TF-IDF namiesto BERT a manuálnom ladení namiesto GridSearch. |
| **Zistiť rozdelenie typov rizík podľa kategórií produktov.** | Asistent pomohol spracovať počty podľa dvojice `product-category` / `hazard-category` v trénovacom datasete a interpretovať najčastejšie kombinácie. |

**Rozlíšenie príspevkov a kontrola výsledkov.** Pri práci Denysa ChatGPT slúžil ako vysvetľujúci a programátorský pomocník; poskytoval tiež návrhy úprav kódu a návrhy textov do správy. Nešlo len o pravopisné korektúry. Denys vykonával príkazy vo svojom prostredí, zadával experimentálne parametre a posielal skutočné výstupy na kontrolu. Uvedené skóre pochádzajú z týchto lokálnych behov. Podrobnejšie implementácie BERT, CICLe, úloha ST2 a príslušné testy sú opísané samostatne pri práci Nikitu. ChatGPT použitý na podporu vývoja **nie je totožný** s modelom SmolLM2 používaným v experimente CICLe.

## Jazykový model ako súčasť experimentu

Pri teste CICLe sme použili **SmolLM2-135M-Instruct, GGUF Q4_K_M**, cez llama.cpp. Model dostal názov správy a podobné označené tréningové príklady. Mal vybrať prípustný štítok; pri ST2 prompt obsahoval aj zoznam kandidátov. Ak sa odpoveď nedala priradiť k prípustnému štítku, použil sa prvý kandidát základného klasifikátora.

[JSON plného behu](../output/cicle_smollm2_test.json) obsahuje všetkých 3 988 pôvodných promptov a odpovedí v poli `llm_log`. Pri každom volaní je uvedená predikcia, prvý kandidát a príznak náhradného výberu `used_fallback`. Pole `settings` identifikuje model, verziu, kvantizáciu a nastavenia generovania.

Na 997 testovacích správach dosiahol CICLe so SmolLM2 **ST1 0,4515 a ST2 0,2334**. Variant bez volaní LLM dosiahol **ST1 0,4740 a ST2 0,2461**. Pri 72,1 % volaní sa použil náhradný výber; výsledok preto opisuje konkrétnu konfiguráciu modelu a spracovania odpovedí.
