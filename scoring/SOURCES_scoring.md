# Джерела — оцінка сумісності HLA (Катя)

Джерела згруповані за тим, яке рішення в коді (`scoring/similarity.py`, `scoring/config.py`) вони обґрунтовують.

## 1. Номенклатура HLA
*Обґрунтовують: порівняння лише перших двох полів, бали 2 / 1 / 0, null-алелі (суфікс `N`).*

1. WHO Nomenclature Committee for Factors of the HLA System. *Nomenclature for Factors of the HLA System: naming alleles.* https://hla.alleles.org/pages/nomenclature/naming_alleles/ — поля назви алеля, суфікси, null-алелі.
2. Schäfer C. et al. Hapl-o-Mat: open-source software for HLA haplotype frequency estimation from ambiguous and heterogeneous data. *BMC Bioinformatics*. 2017;18:284. https://doi.org/10.1186/s12859-017-1692-y — 1 поле = група алелів, 2 поля = ідентична послідовність амінокислот.
3. Lehmann C., Pehnke S., Weimann A. et al. Extended genomic HLA typing identifies previously unrecognized mismatches in living kidney transplantation. *Frontiers in Immunology*. 2023. https://doi.org/10.3389/fimmu.2023.1094862 — у розподілі органів типують на рівні антигену; 2 поля допомагають обрати кращого донора.

## 2. Локуси A, B, DR і ваги DR > B > A
*Обґрунтовують: облік лише A, B, DRB1; ваги `{"A": 1, "B": 2, "DRB1": 3}`; формат незбігів «A-B-DR». Порядок ваг підтверджено джерелами, конкретні числа 1-2-3 — вибір моделі.*

4. Shi X., Lv J., Han W., Zhong X., Xie X., Su B., Ding J. What is the impact of human leukocyte antigen mismatching on graft survival and mortality in renal transplantation? A meta-analysis of 23 cohort studies involving 486,608 recipients. *BMC Nephrology*. 2018;19:116. https://doi.org/10.1186/s12882-018-0908-3 — незбіги за DR значуще погіршують виживання трансплантата. **Головне джерело для ваг.**
5. Zachary A.A., Leffell M.S. HLA Mismatching Strategies for Solid Organ Transplantation – A Balancing Act. *Frontiers in Immunology*. 2016;7:575. https://doi.org/10.3389/fimmu.2016.00575 — огляд: переваги збігу HLA, роль B і DR.
6. Kim J.J., Fuggle S.V., Marks S.D. Does HLA matching matter in the modern era of renal transplantation? *Pediatric Nephrology*. 2021;36(1):31–40. https://doi.org/10.1007/s00467-019-04393-6 — роль збігу HLA за сучасної імуносупресії.
7. Newstead C. Allocation of kidney transplants in the UK. *British Journal of Hospital Medicine*. 2011;72(12):698–701. https://doi.org/10.12968/hmed.2011.72.12.698 — тканинний тип для нирки = A, B, DR; запис незбігів «000» … «222».
8. Niemann M., Lachmann N., Geneugelijk K., Spierings E. Computational Eurotransplant kidney allocation simulations demonstrate the feasibility and benefit of T-cell epitope matching. *PLoS Computational Biology*. 2021;17(7):e1009248. https://doi.org/10.1371/journal.pcbi.1009248 — Eurotransplant рахує незбіги за HLA-A, -B, -DR.
9. de Ferrante H. *Kidney allocation in Eurotransplant* (розділ 6 дисертації). https://hansdeferrante.github.io/thesis_eurotransplant/CHprefacekidney.html — консенсус DR > B > A; мінімальні критерії збігу (аналог порогу).

## 3. Напрямок незбігу і гомозиготи
*Обґрунтовує: функцію `mismatches` (рахує лише антигени донора, яких немає в реципієнта) і те, що гомозигота несе один антиген.*

10. Organ Procurement and Transplantation Network (OPTN). *OPTN Policies. Policy 1: Administrative Rules and Definitions — «Antigen mismatch».* https://optn.transplant.hrsa.gov/media/eavh5bf3/optn-policies-effective-as-of-dec-6-2021-e-signature.pdf

## 4. Група крові (ABO)
*Обґрунтовують: таблицю `BLOOD` у `scoring/config.py` і заборону несумісних пар (`-1` у матриці).*

11. National Kidney Foundation. *Blood typing (ABO compatibility).* https://www.kidney.org/kidney-topics/blood-tests-transplant — O — універсальний донор, AB — універсальний реципієнт.
12. MedlinePlus, U.S. National Library of Medicine. *ABO incompatibility.* https://medlineplus.gov/ency/article/001306.htm — антитіла проти антигенів A і B, яких у людини немає.

## 5. Приклади null-алелів DRB1 (для пояснення)

13. Wiley, *HLA* 2018 (PubMed 29624898). HLA-DRB1\*15:148N — нульовий алель через делецію одного нуклеотиду в DRB1\*15:01:01:01. https://pubmed.ncbi.nlm.nih.gov/29624898/
14. Description of the first HLA–DRB1 null allele (DRB1\*07:10N). *Immunogenetics*. 2007;59(6):507–510. https://doi.org/10.1007/s00251-007-0211-0

## Рішення в коді та їхні джерела

| Рішення | Де в коді | Джерела |
|---|---|---|
| Порівнюємо лише перші два поля; 2 / 1 / 0 бали | `allele_score` | [1], [2], [3] |
| Null-алелі (`N`) не дають збігу | `allele_score` | [1], [13], [14] |
| Облік лише A, B, DRB1 | `WEIGHTS` | [7], [8] |
| Ваги DR > B > A | `WEIGHTS` | [4], [5], [9] |
| Незбіги з боку донора, формат «A-B-DR» | `mismatches` | [7], [10] |
| Гомозигота = один антиген | `locus_score`, `mismatches` | [10] |
| Сумісність за групою крові | `BLOOD`, `blood_ok` | [11], [12] |
