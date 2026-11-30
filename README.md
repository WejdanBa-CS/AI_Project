<div align="center">

# Customer Segmentation using K-Means Clustering

**Artificial Intelligence (361 CCS-3) - Student Lab Mini Project**<br>
King Khalid University - College of Computer Science - 1st Semester 1448 H<br>
Group 3 - Instructor: Dr. Sangita Babu

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-none-2ea44f)
![Algorithm](https://img.shields.io/badge/algorithm-K--Means%2B%2B-orange)
![Gemini API](https://img.shields.io/badge/Gemini%20API-optional-8E75B2?logo=googlegemini&logoColor=white)

**[Project Report (PDF)](Group3_KMeans_Customer_Segmentation_Report.pdf)** ·
**[Source Code](kmeans_customer_segmentation.py)** ·
**[Output Screenshots](screenshots/)** ·
**[How to Run](#how-to-run)**

<img src="figures/final_segments.png" width="70%" alt="Final customer segments found by K-Means">

</div>

---

## About the project

A shopping mall wants to understand its customers so it can send the right offer to the right person. We implemented the **K-Means clustering algorithm from scratch in Python** - without scikit-learn or NumPy - to group customers by **Annual Income** and **Spending Score** into segments, then linked every segment to a marketing strategy.

We also analysed how the algorithm behaves with different **input sizes** (5, 10, 20 and up to 1,000 customers) and **parameters** (number of clusters K), and added an optional **Google Gemini API** feature that describes every segment in natural language.

<div dir="rtl">

### نبذة عن المشروع

مشروعنا يطبّق خوارزمية **K-Means** لتقسيم عملاء مركز تسوق إلى شرائح حسب **الدخل السنوي** و**معدل الصرف**، عشان كل شريحة توصلها العروض المناسبة لها. كتبنا الخوارزمية من الصفر بلغة Python بدون أي مكتبات جاهزة، وجرّبناها على أحجام مختلفة من البيانات (5 و10 و20 عميل) وبقيم مختلفة لعدد الشرائح K، وقارنّا وقت التنفيذ والنتائج. وأضفنا ميزة اختيارية تستخدم **مفتاح Gemini API** عشان نموذج ذكاء اصطناعي يكتب وصف وتوصية تسويقية لكل شريحة.

التقرير الكامل في ملف [PDF](Group3_KMeans_Customer_Segmentation_Report.pdf)، وصور تشغيل البرنامج في مجلد [screenshots](screenshots/).

</div>

## Project requirements

| # | Requirement | Mark | Where to find it |
|:-:|---|:-:|---|
| 1 | Overview of the algorithm and its relevance to AI | 1 | Report, Section 1 |
| 2 | Computational complexity (theoretical bounds and empirical observations) | 1 | Report, Section 2 |
| 3 | Data structures used | 1 | Report, Section 3 |
| 4 | Python implementation and analysis with varying input sizes and parameters | 2 | [`kmeans_customer_segmentation.py`](kmeans_customer_segmentation.py), Report Sections 4-6 |
| - | Output screenshots | - | [`screenshots/`](screenshots/), Report Section 5 |

## How K-Means works

1. Choose the number of clusters **K**.
2. Initialise K centroids with **K-Means++**, so they start far apart.
3. **Assignment step** - assign each customer to the nearest centroid (Euclidean distance).
4. **Update step** - move each centroid to the mean of its customers.
5. Repeat steps 3 and 4 until the centroids stop moving.

The goal is to minimise the **Within-Cluster Sum of Squares (WCSS)**, also called inertia:

$$J=\sum_{j=1}^{K}\sum_{x\in C_j}\lVert x-\mu_j\rVert^2$$

## Results

### Choosing the number of segments

The elbow method tested K = 1 to 8 on 20 customers. The inertia drops sharply until **K = 5** and then flattens, so the program chose 5 segments - exactly the number of customer groups hidden in the data.

<p align="center">
  <img src="figures/elbow_method.png" width="60%" alt="Elbow method">
</p>

| Cluster | Customers | Average income, spending | Segment | Marketing strategy |
|:-:|:-:|:-:|---|---|
| 1 | 4 | 23.0k$, 81.2 | Low income / High spending | Discounts and bundles |
| 2 | 4 | 27.2k$, 16.5 | Low income / Low spending | Low-cost deals |
| 3 | 4 | 53.5k$, 46.8 | Medium income / Medium spending | Regular campaigns |
| 4 | 4 | 87.2k$, 11.2 | High income / Low spending | Personalised promotions |
| 5 | 4 | 88.0k$, 85.0 | High income / High spending | VIP: loyalty program, premium offers |

### Different input sizes and values of K

<p align="center">
  <img src="figures/clusters_k3_5_10_20.png" width="95%" alt="Clusters for 5, 10 and 20 customers">
</p>

- Increasing K from 2 to 5 lowers the inertia by about 95% for 20 customers, but more than doubles the execution time: more clusters are tighter, but slower and harder to use in marketing.
- From 100 to 1,000 customers, the time per iteration grew about 7-8x for 10x more data, close to the linear cost predicted by the theory.
- K-Means converged in only 1 to 14 iterations in every experiment.

<p align="center">
  <img src="figures/scalability.png" width="95%" alt="Execution time as the number of customers grows">
</p>

### Program output

<p align="center">
  <img src="screenshots/05_part3_elbow_method.png" width="85%" alt="Program output: elbow method and final segments">
</p>

All screenshots are in the [`screenshots/`](screenshots/) folder, and the full console output is in [`output.txt`](output.txt).

## Complexity

| | Complexity |
|---|---|
| One iteration (the assignment step dominates) | O(n · K · d) |
| Total time | O(n · K · d · i) |
| Memory | O((n + K) · d) |

*n = customers, K = clusters, d = features (2), i = iterations.*
Finding the optimal clustering is NP-hard, so K-Means is a heuristic that converges to a local optimum - in practice after very few iterations.

## Data structures

| Structure | Used for |
|---|---|
| List of dictionaries | Customer records `{id, income, score}` |
| Tuples / list of tuples | Feature vectors and centroids |
| List of integers | Cluster label of each customer |
| Dictionary of lists | Cluster number → points in the cluster (O(1) append) |
| Dictionary with tuple keys | (income level, spending level) → marketing strategy |
| JSON (nested dicts and lists) | Gemini API request and response |

## How to run

You only need **Python 3.8 or newer** - no libraries to install.

```bash
git clone https://github.com/WejdanBa-CS/AI_Project.git
cd AI_Project
python3 kmeans_customer_segmentation.py
```

On Windows, use `python` instead of `python3`.

### Optional: AI insights with a Gemini API key

1. Get a free key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy [`.env.example`](.env.example) to a new file named `.env` in the project folder and put your key in it:

```bash
GEMINI_API_KEY=your-key
```

3. Run the program as usual: `python3 kmeans_customer_segmentation.py`

The `.env` file is listed in `.gitignore`, so your key is never uploaded to GitHub. You can also use the `GEMINI_API_KEY` environment variable instead; if no key is found, the program asks for it with hidden input (press Enter to skip) and otherwise uses its built-in strategies. The key is never written in the code or printed.

> **macOS:** if you see an SSL certificate error, run `pip3 install certifi`.

### Rebuilding the report

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python make_report.py
```

This regenerates `output.txt`, the screenshots, the charts and the PDF from a single run, so all the numbers match.

## Project structure

```
├── kmeans_customer_segmentation.py                 # K-Means, experiments and Gemini API feature
├── make_report.py                                  # Builds the screenshots, charts and PDF report
├── requirements.txt                                # Libraries needed by make_report.py only
├── .env.example                                    # Template for your Gemini API key (.env)
├── Group3_KMeans_Customer_Segmentation_Report.pdf  # Full project report
├── output.txt                                      # Console output of the program
├── screenshots/                                    # Output screenshots (one per part)
└── figures/                                        # Charts used in the report
```

## Team - Group 3

| Student ID | Name |
|---|---|
| 445804653 | Sarah Fahad Akala |
| 445803604 | Afnan Hamdan |
| 444815625 | Rania Mohammed |
| 444820762 | Wejdan Bandar Alamri |
| 443806611 | Ruba Ali Al-asiri |

## References

- Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*.
- Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *SODA*.
- Russell, S., & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4th ed.).
