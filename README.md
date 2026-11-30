# Customer Segmentation using K-Means

Artificial Intelligence (361 CCS-3) project - King Khalid University, Group 3.

In this project we used the K-Means clustering algorithm to divide mall customers into groups based on their annual income and spending score. We wrote K-Means ourselves in Python (without scikit-learn) and tested it with different numbers of customers and different values of K.

![Customer segments](figures/final_segments.png)

## What we did

- Implemented K-Means with K-Means++ initialization
- Used the elbow method to choose the number of clusters
- Compared the results and execution time for 5, 10 and 20 customers with different values of K
- Used the Gemini API to suggest a marketing idea for each customer group

## Results

The elbow method chose K = 5, and the customers were divided into five groups: low income / high spending, low income / low spending, medium income / medium spending, high income / low spending, and high income / high spending.

![Elbow method](figures/elbow_method.png)

More details about the complexity, the data structures and the experiments are in the [report](Group3_KMeans_Customer_Segmentation_Report.pdf).

## Run

```bash
python3 kmeans_customer_segmentation.py
```

## Team

| Name | ID |
|---|---|
| Sarah Fahad Akala | 445804653 |
| Afnan Hamdan | 445803604 |
| Rania Mohammed | 444815625 |
| Wejdan Bandar Alamri | 444820762 |
| Ruba Ali Al-asiri | 443806611 |

Instructor: Dr. Sangita Babu
