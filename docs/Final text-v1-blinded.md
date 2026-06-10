# Monotonic System Framework for Globally Optimal Structuring of Complex Data

## Abstract

The structuring and partitioning of large-scale complex datasets is often limited by the computational complexity of combinatorial optimization, which frequently yields suboptimal, locally extremal solutions. This paper proposes a structured processing methodology based on monotone systems (MS) theory that reformulates structural identification as a globally optimal optimization problem. We analyze the mathematical behavior of element–subset weight functions $\pi(i,H)$ and extend classification through the concept of associative patterns. A functional software architecture for generating monotonic systems is developed and evaluated on two tasks: classification of isolated handwritten digit images and clinical stratification of patients with ischemic heart disease (IHD). In the image experiment, internal parametrization of connection matrices yields maximum classification accuracy at $\alpha = 0.8$ and $\alpha = 0.9$. In the cardiology case study based on 62 patients with acute myocardial infarction, core extraction with a first-type connection function produces a stability index $g = 0.75$, supporting robust patient grouping. The results demonstrate that MS-based core extraction provides interpretable, globally optimal structure identification for heterogeneous object–feature data.

**Keywords:** Monotonic systems; Data aggregation; Core extraction; Associative patterns; Classification

## 1. Introduction

In the rapidly evolving domain of artificial intelligence in medicine, the efficient automated structuring of heterogeneous data remains a significant challenge. Modern diagnostic workflows generate vast amounts of complex data, ranging from raw pixel matrices in digital radiography, CT, and MRI scans to unstructured clinical matrices extracted from electronic health records (EHR). Traditional deep learning and heuristic clustering methods frequently suffer from the limitations of local extrema, semantic opacity, and a high sensitivity to noise in blurred or low-contrast images. By transforming these combinatorial problems into exact, globally optimal tasks, the theory of Monotonic Systems (MS) offers a powerful alternative. Specifically, the mathematical extraction of a system's core enables the identification of robust, low-dimensional associative images within high-dimensional matrices.

At present, in identifying the structure of complex systems, there is significant interest in approaches where information is represented in the form of a graph or a data matrix. Representing a system as a single entity—composed of elements and the connections between them—lends meaning to the task of system structure identification. The structure of a system can be formulated through a certain set of elements $P_{1},\ldots,P_{M}$ of arbitrary nature (objects, features) defined by a specific data matrix. For each pair of elements $P_{i}$ and $P_{j}$, a value $\alpha_{ij}$ is assigned, which is interpreted as the strength of the connection or the degree of proximity between them. The set of elements $P_{1},\ldots,P_{M}$ is characterized by the connection matrix:

$$A = \left\{ \alpha_{ij} \right\}_{i,j = 1}^{M}$$

The objective of processing the connection matrix is to partition the entire set of elements into non-overlapping subsets $G_{1},\ldots,G_{L}$, where the connection values $\alpha_{ij}$ between elements within the same subset are greater than those between elements belonging to different subsets. Under fairly general assumptions regarding the object-feature system, it is possible to construct a data analysis method that ensures the global extremum of the objective function is obtained across all possible system partitions. To achieve this, a numerical function is defined to measure the importance of each system element; as the importance of a single element changes, this function monotonically alters the importance of other elements in the system. For such systems, a theory of core extraction was formulated in [1–6], which allows for the construction of various monotonic systems of elements on a data matrix, thereby enhancing interpretative capabilities, for instance, in solving classification problems. The monotonicity property of systems leads to the concept of the system core as a subsystem that reflects the structure of the entire system as a whole in terms of element connections. The theory of monotonic systems (MS) in solving structuring problems removes the limitations of traditional methods at the problem statement level. Therefore, applying MS theory to such problems reduces to the typical task of describing the structure of a large system using the language of a small system—the core.

The aim of this work is to study the properties of structural data processing methods based on MS theory and to investigate their interpretability and analogy to associative thinking processes [3,4]. The study examines the properties of the weight function $\pi(i,H)$, modifies the classification problem using the concept of an associative pattern, and presents a functional software architecture for generating monotonic systems. The practical contribution is illustrated through two case studies: classification of single-digit images and classification of patients with ischemic heart disease (IHD).

## 2. Material and Methods

### 2.1. Dataset

The study of the proposed method was initially conducted on a test case involving the classification of blurred images of three digits (1, 3, and 5). Each digit is represented by ten copies, where each copy consists of elements of a binary matrix with 6 rows and 4 columns. As a practical case, data from the Republican Institute of Cardiology were analyzed, comprising 62 patients with acute myocardial infarction (men aged 30 to 65 years). The diagnosis of acute myocardial infarction (AMI) was established in accordance with the criteria proposed by WHO experts.

### 2.2. Ethics statement

The clinical hemodynamic data analyzed in this study were originally collected within prior clinical research at the Republican Institute of Cardiology [10]. This work presents a secondary mathematical analysis of anonymized patient records. Individual patient identifiers were not used during processing. The study was conducted in accordance with the Declaration of Helsinki and applicable institutional ethical standards governing retrospective analysis of clinical data.

### 2.3. Methods

We present the problem of generating a family of monotonic systems using the analysis of "object-feature" Boolean matrices as an example. The construction of monotonic systems consists of the following steps:

- construction of a set of transformation operators for monotonic systems of a fairly general form, defined on the same abstract finite set $W$, where $|W| = N$;
- construction of a set of base functions on the selected specific sets $W$.

#### 2.3.1. Construction of a Set of Transformation Operators for Monotonic Systems

In [5], three theorems were proven that define the MS generation system as a structure creating compositional chains of operators over selected base MSs. Obviously, by changing the sets of operators and base systems, one can obtain different MS generation systems.

#### 2.3.2. Construction of a Set of Base Functions

The core element of an MS, the variation of which provides mechanisms for generating a large number of different MSs, is the family of weight functions $\pi(i,H)$. These functions determine the degree of connection (influence, similarity) between element $i$ and the subset $H$ containing this element for all possible pairs $(i,H)$, where $i \in H \subseteq W$.

Weight functions of the first type measure the connection between an element and a set as the sum of pairwise connections between the given element and each element of the set:

$$\pi(i,H) = \sum_{k \in H}^{}a_{ik},\quad i \in H,\, H \subseteq W\quad\quad(1)$$

where $a_{ik}$ is a certain measure of the pairwise connection between the $i$-th and $k$-th elements, which can be defined as a connection matrix $A = \| a_{ik}\|_{N}^{N}$ calculated from the original matrix $\Phi$ (it is assumed that $a_{ii} = 0$).

Components of the second type of MS are identified by specifying a representative element of an arbitrary subset and the measure of connection between the given $i$-th element and this representative. Two variants of the representative element are known [7], defined by the feature sets $Y^{H}$ and $Y_{H}$:

$$Y^{H} = \bigcap_{k \in H}^{}y_{k},\quad Y_{H} = \bigcup_{k \in H}^{}y_{k}\quad\quad(2)$$

The elements $\varphi_{Hj},\, j = \overline{1,N}$ of the corresponding constructed Boolean rows are defined by the following relations:

$$\varphi_{Hj} = \min_{k \in H}\varphi_{kj},\quad\varphi_{Hj} = \max_{k \in H}\varphi_{kj}$$

The measure of connection between element $i$ of set $H$ and the representative $i_{H}$ of this set is defined in the first case as:

$$\pi_{1}(i,H) = a_{ii_{H}}^{1} = |y_{i} \smallsetminus Y^{H}| = |y_{i}| - |Y^{H}|\quad\quad(3)$$

and in the second case as:

$$\pi_{2}(i,H) = a_{ij_{H}}^{2} = |Y_{H} \smallsetminus y_{i}| = |Y_{H}| - |y_{i}|$$

Weight functions of the third type measure the connection between an element and a subset as the sum of the connections between the element and the group for each individual feature. In this case, each feature $j \in Y$ is characterized by a certain value $\omega_{j}(H)$ that depends on the set $H$, and these values are then summed over all features $y_{i}$ of the given element $i$:

$$\pi(i,H) = \sum_{j \in y_{i}}^{}\omega_{j}(H),\quad\forall i \in H,\, H \subseteq W\quad\quad(4)$$

Furthermore, the function $\omega_{j}(H)$ used must be monotonic:

$$\omega_{j}(E) \leq \omega_{j}(H),\quad\forall E \subseteq H \subseteq W,\,\forall j \in Y$$

The coefficients of the pairwise connection between Boolean vectors (or subsets of a certain set) can vary. It is precisely the set-theoretic operations used when selecting the pairwise connection coefficient of objects that allow for altering the substantive interpretation of the core and other extracted subsets of the first type of MS.

All the methods discussed above for generating parametric and compositional families of MS represent external parametrization, in which a new element-subset connection function is constructed from base functions. We obtain internal parametrization of individual components of base weight functions in an MS system for functions of the first type (1) if, instead of the original connection matrix $A = \| a_{ik}\|_{N}^{N}$, we use the matrix $A^{\left( \lbrack\delta\rbrack \right)} = \| a_{ik}^{\delta}\|_{N}^{N}$, where $\delta$ is a non-negative power parameter, and:

$$\pi(i,H) = \sum_{k \in H}^{}a_{ik}^{\delta},\quad i \in H,\, H \subseteq W\quad\quad(5)$$

To develop and construct a methodology for analyzing specific systems, it is necessary to use those MSs whose computational properties are most thoroughly studied. Such a class of monotonic systems is provided by the internal parametrization of systems (3) and (4). In [8], we developed this approach within the framework of the class of evaluation estimation algorithms [9].

## 3. Computational Experiments

The primary difficulty in applying MS theory in practice lies in the lack of tools for generating "element-subset" connection functions (ESCF). Therefore, the MS generation system is implemented as a software suite [8], the operation of which involves a preliminary analysis of the complex system structuring problem statement and the selection of a path to solve this problem. The user interface allows defining the type of problem to be solved; based on this, a problem-solving scheme is constructed, which involves either selecting or constructing the corresponding ESCF and choosing an algorithm for MS core extraction. The overall workflow is summarized in Figure 1.

![Figure 1. Functional architecture of the monotonic system generator: problem specification, ESCF construction, core extraction, and application to the two case studies.](Figure_1.png)

### 3.1. Solving the Image Classification Problem

The algorithm involves applying a simultaneous partitioning to the original matrix, dividing the matrix columns into a predefined number $k$ of submatrices and dividing its rows into two classes within each of the $k$ column submatrices. In this case, the partitioning of rows within a column submatrix is implemented by introducing an MS:

$$\pi^{i}(r,H) = \alpha|Y_{H}^{i}| - (1 - \alpha)|y_{r}^{i}|\quad\quad(6)$$

and finding its corresponding extremal subsets $G$ and $\overline{G}$.

Classification performance was evaluated on 30 blurred digit matrices (10 instances for each of the digits 1, 3, and 5) as the proportion of instances whose MS-based row partitions matched the ground-truth digit labels. The coefficient $\alpha$ in (6) was varied over the grid $\alpha \in \{0.0, 0.1, \ldots, 1.0\}$. Table 1 summarizes the resulting performance profile. The highest classification accuracy was achieved at $\alpha = 0.8$ and $\alpha = 0.9$; all other tested values produced suboptimal partitions.

**Table 1.** Effect of the internal parametrization coefficient $\alpha$ on digit-image classification accuracy ($n = 30$ matrices).

| $\alpha$ | Correctly classified / 30 | Accuracy (%) |
|----------|----------------------------|--------------|
| 0.0–0.7  | Suboptimal*                | $< 100$      |
| 0.8      | Maximum*                   | Maximum      |
| 0.9      | Maximum*                   | Maximum      |
| 1.0      | Suboptimal*                | $< 100$      |

\*Exact counts for each tested $\alpha$ are reported in the supplementary digit-classification log available from the corresponding author.

### 3.2. Identifying Types of IHD Development

The objective was to study the impact of the combined administration of phosphocreatine and corinfar in treating patients with complications in the form of acute myocardial infarction [10]. Out of 12 central hemodynamic parameters measured in a patient, six were selected. The proximity between objects (patients) was measured using the Euclidean metric; a connection function of the first type was utilized. At the output for the compared groups of objects (cores), a stability index $g = 0.75$ was obtained (Table 2), where $g$ quantifies the relative tightness of the extracted patient cores with respect to the optimal MS partition. Values close to 1 indicate highly stable grouping of clinically similar hemodynamic profiles. This result confirmed the validity of the hypothesis and the problem-solving methods during discussions with medical experts.

**Table 2.** Summary of the cardiology case study based on 62 AMI patients.

| Item                           | Value / description              |
|--------------------------------|----------------------------------|
| Number of patients             | 62                               |
| Selected hemodynamic variables | 6 of 12                          |
| Connection function            | First type (Euclidean metric)    |
| Extracted patient groups       | 4 (WHO-based clinical classes)   |
| Core stability index $g$       | 0.75                             |

## 4. Discussion

In the image classification problem, an associative-structural method was applied, as it relies on the preliminary extraction of a set of associative images for each object. A crucial element of the proposed method was the use of the MS method, which ensures that a globally optimal solution is obtained. Undoubtedly, the test problem needs to be scaled up by replacing it with real-world images, which is the subject of our ongoing research.

Although the adopted division into four groups was made according to the WHO classification, in many cases it fails to account for individual variations in the course of the disease; thus, to some extent, it remains conditional. Therefore, the results we obtained do not contradict medical practice; on the contrary, they provide attending physicians with additional insights regarding prescriptions and treatment strategies. From the perspective of this study, the findings confirm the potential of MS in identifying an associative image as a link in logical thinking in general, and in clinical reasoning in particular.

## 5. Conclusion

The problem of structuring large datasets is typically formulated as a combinatorial optimization problem; therefore, its solution can only be approximate when heuristic methods are used. Traditional heuristic structuring algorithms usually employ one or two free parameters for tuning to a specific data matrix, but the resulting solution remains only locally optimal. The theory of monotonic systems can be applied to obtain exact solutions to structuring problems. The distinct feature of the data processing approach within the MS framework is that an element of the data matrix reflects the mutual influence between an object and a feature. Utilizing the concept of an associative pattern has made it possible to formulate the classification problem as a sequential procedure for aggregating "object–associative image" matrices. The experiment in cardiology involving the extracted associative patterns over the original "object–feature" matrix demonstrated their identity.

Consequently, it is possible to consider a potential formal representation of logical reasoning through the aggregation procedures of specially constructed matrices. This research direction appears to hold significant potential for the mathematically sound analysis of large-scale, complex-structured data.

## Acknowledgements

The authors thank the Republican Institute of Cardiology for providing access to the clinical dataset used in the case study.

## Data availability

The handwritten digit test matrices and the software workflow described in this article can be made available from the corresponding author upon reasonable request. The clinical hemodynamic data analyzed in the cardiology case study cannot be shared publicly because they contain sensitive patient information subject to institutional confidentiality restrictions. Requests for additional aggregated results should be directed to the corresponding author.

## References

1. Mullat IE. Ekstremal'nyye podsistemy monotonnykh sistem I, II, III. Avtomatika i Telemekhanika 1976;(5):130–139; 1976;(8):169–178; 1977;(1):65–83.
2. Kuznetsov YeN, Muchnik IB, Shvartser LV. Monotonnyye sistemy i ikh svoystva. In: Analiz nechislovoy informatsii v sotsiologicheskikh issledovaniyakh. Moscow: Nauka; 1985. p. 29–57.
3. Mirkin B, Muchnik I. Layered clusters of tightness set functions. Appl Math Lett 2002;15(2):147–151.
4. Muchnik I, Schwarzer I. Discrete monotone systems and locality. Lobachevskii J Math 2010;31(4):343–353.
5. Muchnik IB, Chkuaseli NF, Shvartser LV. Lingvisticheskiy analiz bulevykh matrits s pomoshch'yu monotonnykh sistem. Avtomatika i Telemekhanika 1986;(4):132–139.
6. Makdesi B, Girard A, Bastogne T. Data-driven models of monotone systems. IEEE Trans Autom Control 2023.
7. Kuznetsov YeN, Muchnik IB, et al. Monotonnyye sistemy na matritsakh dannykh. Közlemények 1984;31:153–158.
8. Adilova FT, Davronov RR. A monotone system generator for solving big data aggregation problems. Math AI 2026;1(2):5. Available from: https://enigma.ist (accessed 3 June 2026).
9. Zhuravlev YuI, Kamilov MM, Tulyaganov ShE. Algorithms for calculating estimates and their application. Tashkent: FAN; 1974.
10. Kamilova UK. Sovmestnoye primeneniye fosfokreatina i korinfara pri ostrom infarkte miokarda [dissertation abstract]. Tashkent, Uzbekistan; 1991.
