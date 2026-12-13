# AgriVision: Text and Sensor-Based RNN Data-Parallel Training and Gradient Aggregation Benchmark



## 1. Project Overview



AgriVision is a research-oriented benchmark project that investigates distributed RNN training and gradient aggregation techniques using agricultural text descriptions and numerical sensor measurements.



The project combines text-based crop observations with environmental sensor features to classify crop health conditions. It evaluates how different numbers of workers affect training performance and compares multiple gradient aggregation techniques.



## 2. Problem Statement



Training machine learning models on large datasets can require significant computational resources. Data-parallel training distributes computation across multiple workers, but gradient synchronization introduces communication overhead.



This project studies the performance of distributed RNN training and evaluates different gradient aggregation methods to understand their effects on execution time and logical communication payload.



## 3. Objectives



- Develop an RNN model using agricultural text and sensor inputs.

- Generate and preprocess a structured agricultural dataset.

- Compare single-worker and multi-worker training.

- Evaluate training time, accuracy, speedup and parallel efficiency.

- Compare All-Reduce, Top-K Compression, Gradient Fusion and Quantized Aggregation.

- Analyze aggregation execution time and logical payload reduction.



## 4. Technologies Used



- Python 3.12

- PyTorch

- Pandas and NumPy

- Scikit-learn

- Matplotlib

- PyTorch Distributed Data Parallel (DDP)

- Gloo communication backend



## 5. Dataset Description



The project uses a synthetically generated dataset containing 80,000 records.



Each record includes:



**Text features**

- Crop observation

- Agricultural condition description

- Environmental symptoms



**Numerical sensor features**

- Temperature

- Humidity

- Soil moisture

- Soil pH



**Classification categories**

1. Healthy

2. Water Stress

3. Heat Stress

4. Nutrient Deficiency

5. Disease Risk



Dataset split:

- Training: 64,000 records

- Testing: 16,000 records



Note: The dataset is synthetically generated using predefined text templates and sensor-value ranges. It is not collected from real agricultural fields.



## 6. Model Architecture



The project uses a multimodal Recurrent Neural Network (RNN).



Processing pipeline:



1. Text tokenization and embedding.

2. RNN processing of text sequences.

3. Dense processing of numerical sensor features.

4. Feature concatenation.

5. Fully connected classification layer.

6. Five-class output prediction.



## 7. Distributed Training Methodology



PyTorch Distributed Data Parallel (DDP) is used with the Gloo backend.



The model is evaluated using:



- 1 worker

- 2 workers

- 4 workers

- 6 workers

- 8 workers



Global batch size: 192



Number of epochs: 5



Optimizer: Adam



Learning rate: 0.001



Loss function: Cross Entropy Loss



### Distributed Training Results

| Workers | Training Time (s) | Accuracy (%) | Speedup |
|---:|---:|---:|---:|
| 1 | 23.66 | 100.00 | 1.00x |
| 2 | 14.08 | 100.00 | 1.68x |
| 4 | 12.06 | 98.21 | 1.96x |
| 6 | 16.49 | 97.08 | 1.43x |
| 8 | 18.29 | 96.13 | 1.29x |

Four workers achieved the lowest measured training time of 12.06 seconds.



## 8. Gradient Aggregation Techniques



Four gradient aggregation approaches are benchmarked.



### 8.1 All-Reduce

Combines gradients from multiple workers using distributed sum and averaging.



### 8.2 Top-K Gradient Compression

Selects the largest-magnitude gradient values and communicates their indices and values.



### 8.3 Gradient Fusion

Combines multiple gradient tensors into a single communication buffer before aggregation.



### 8.4 Quantized Aggregation

Converts floating-point gradient values into an 8-bit representation before aggregation.



### Aggregation Benchmark Results

| Method | 2 Workers (s) | 4 Workers (s) |
|---|---:|---:|
| All-Reduce | 0.024398 | 0.002635 |
| Top-K Compression | 0.029882 | 0.036091 |
| Gradient Fusion | 0.017480 | 0.004730 |
| Quantized Aggregation | 0.010339 | 0.017328 |


### Logical Payload Reduction

| Method | Estimated Payload Reduction |
|---|---:|
| All-Reduce | 0% |
| Top-K Compression | 70% |
| Gradient Fusion | 0% |
| Quantized Aggregation | 75% |

These payload figures are logical estimates per worker, not measured network traffic. The benchmark uses local Gloo communication and object gathering for compressed representations.



## 9. Performance Analysis



- Four workers achieved the best measured distributed training time.

- Increasing the worker count beyond four did not improve performance.

- Quantized aggregation was fastest in the two-worker aggregation experiment.

- All-Reduce was fastest in the four-worker aggregation experiment.

- Top-K compression reduced the estimated payload but had higher execution time in these experiments.

- Communication and process synchronization overhead can affect distributed performance.



## 10. Project Structure



```text

AgriVision-RNN/

│

├── datasets/

│   ├── agri_vision_full.csv

│   ├── agri_vision_train.csv

│   └── agri_vision_test.csv

│

├── models/

│   └── rnn_model.py

│

├── modules/

│   ├── generate_dataset.py

│   ├── preprocess.py

│   └── aggregation.py

│

├── experiments/

│   ├── train_single.py

│   ├── train_distributed.py

│   ├── aggregation_benchmark.py

│   ├── plot_results.py

│   ├── plot_aggregation.py

│   └── final_analysis.py

│

├── results/

│   ├── distributed_results.csv

│   ├── aggregation_results.csv

│   ├── final_training_analysis.csv

│   └── final_aggregation_analysis.csv

│

├── graphs/

│   ├── distributed_training_time.png

│   ├── distributed_accuracy.png

│   ├── aggregation_execution_time.png

│   └── aggregation_payload.png

│

└── README.md

```



## 11. Limitations



- The dataset is synthetic and does not represent real field-collected observations.

- Experiments run on CPU workers on one computer rather than separate physical machines.

- Local communication measurements do not represent a real distributed network.

- Aggregation timing can vary between runs.

- The aggregation benchmark uses logical payload estimates rather than packet-level network measurements.

- Model accuracy on synthetic data does not establish real-world agricultural diagnostic performance.



## 12. Future Scope



- Validate the model using real agricultural datasets.

- Extend experiments to multiple physical machines or cloud instances.

- Evaluate GPU-based distributed training.

- Study additional gradient compression and communication optimization techniques.

- Evaluate model generalization under real-world agricultural conditions.



## 13. Conclusion



This project implements a multimodal RNN for synthetic agricultural text and sensor data and investigates data-parallel training across different worker configurations.



The experiments show that increasing the number of workers does not always improve performance. Four workers provided the best measured training time in the tested configurations.



The gradient aggregation experiments also demonstrate trade-offs between execution time and logical communication payload. The results provide a foundation for further investigation into efficient distributed machine learning.



---



**Project:** AgriVision Text and Sensor-Based RNN Data-Parallel Training and Gradient Aggregation Benchmark



**Purpose:** Academic research and performance benchmarking.

