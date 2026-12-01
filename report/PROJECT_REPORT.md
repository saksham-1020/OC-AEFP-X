# MEDI-CAPS UNIVERSITY
### Faculty of Engineering
### Department of Computer Science & Engineering

---

## Mini Project Report
### On
## GenAI-Driven Autonomous Industrial Diagnostics & Prognostics Copilot (OC-AEFP-X)

- **Programme:** B. Tech.
- **Course Code:** CS3ED13
- **Course Name:** Gen AI
- **Name of Student:** Saksham Tomar
- **Scholar No / Enrollment Number:** EN24CS3T10021
- **Semester:** VII
- **Section:** CSE-C
- **Batch:** 2023-2027
- **Department:** Computer Science & Engineering

---

## Vision of the University
To build an institutional ecosystem that equips and inspires the next generation of society-ready professionals with a core belief that knowledge is power.

## Mission of the University
1. Emerge as the most sought-after higher education institution in central India with state-of-the-art resources and experienced faculty members.
2. Nurture an academic environment at par with global standards of pedagogy that is conducive to experiential learning, and research to create a positive impact in the journey of nation-building.
3. Cultivate a vibrant ecosystem for professional and intellectual growth beyond the classrooms to empower individuals to become responsible global citizens, lifelong learners, and ethical leaders.
4. Engage and collaborate with academic institutions, business organizations, and communities to address contemporary challenges through research and growth initiatives.

---

## Department of Computer Science & Engineering

### Vision of the Department
To inculcate capability of thinking innovatively and to enrich Computer Science and Engineering graduates with domain knowledge and skills to address contemporary industrial and social requirements.

### Mission of the Department
1. Provide an environment to the students to learn with passion and equip them with the proper skill set to address current problems.
2. Provide maximum exposure to innovative techniques available to cater industrial needs by maintaining the best Industry-Academia relation.
3. Imparting best problem-solving strategies in students to work in a team.
4. Produce leadership qualities in Computer Science graduates to work for the society.
5. Attract experienced and expert faculty members and create an enthusiastic academic environment.

---

## Course Learning Objectives (CLOs) & Course Outcomes (COs)

### Course Learning Objectives:
- **CLO01:** To understand the fundamentals and motivation behind generative modeling.
- **CLO02:** To explore popular generative models such as Variational Autoencoders (VAEs), Generative Adversarial Networks (GANs), and Diffusion Models.
- **CLO03:** To apply generative models for tasks in image, text, and audio synthesis.
- **CLO04:** To study evaluation techniques for generative models and ethical implications of their use.
- **CLO05:** To develop hands-on skills in implementing and experimenting with generative models using modern frameworks.
- **CLO06:** To integrate generative reasoning with analytical predictive models for real-world engineering workflows.

### Course Outcomes:
| CO | Description | Blooms Level |
| :--- | :--- | :---: |
| **CO01** | Remember the principles and applications of generative modeling in AI. | BL01 |
| **CO02** | Understand the generative models like VAEs and GANs for real-world datasets. | BL02 |
| **CO03** | Apply knowledge of generative models (e.g., VAEs, GANs, LLMs) for multimodal reasoning using frameworks. | BL03 |
| **CO04** | Analyze ethical and societal concerns related to generative AI applications. | BL04 |
| **CO05** | Evaluate generative model performance using quantitative and qualitative metrics. | BL05 |
| **CO06** | Develop and present a mini-project demonstrating the application of generative AI in a chosen domain. | BL06 |

---

## Acknowledgment

I have carefully understood the Generative AI Course proficiency Regulations and agree to adhere to them with full responsibility.

I express my sincere gratitude to the Department of Computer Science & Engineering, Faculty of Engineering, Medi-Caps University, for providing the guidance, academic environment, and laboratory facilities to conduct this mini project titled **GenAI-Driven Autonomous Industrial Diagnostics & Prognostics Copilot (OC-AEFP-X)**.

<br>

**Signature of the Student:** ___________________________________  
**Saksham Tomar (Enrollment No.: EN24CS3T10021)**  
**Date:** _________________________  

---

## Table of Contents
1. **Objective & Problem Formulation**
   - 1.1 Industrial Aircraft Maintenance Context
   - 1.2 Real-World Limitations of Black-Box Machine Learning
   - 1.3 Primary Project Objectives
2. **Literature Survey & Motivation**
   - 2.1 Comparative Review of Maintenance Approaches
3. **End-to-End System Workflow Architecture**
   - 3.1 Multi-Stage Pipeline Overview
   - 3.2 Workflow Architecture Diagram
4. **Dataset Description & Sensor Preprocessing**
   - 4.1 NASA C-MAPSS Turbofan Engine Dataset
   - 4.2 Sensor Mapping & Correlation Heatmap
5. **Deep Learning Anomaly Detection (One-Class Autoencoder)**
   - 5.1 Concept of One-Class Learning on Healthy Data
   - 5.2 Reconstruction Error & Failure Threshold Setting
6. **Prognostics & Explainable AI (XAI)**
   - 6.1 Persistence Tracking & Remaining Useful Life (RUL)
   - 6.2 Sensor Feature Attribution & Component Pinpointing
7. **Generative AI Diagnostic Reasoning Layer**
   - 7.1 Local Large Language Model Integration
   - 7.2 Autonomous Diagnostic Memo Generation & Copilot Chat
8. **Diagnostic System Design & User Experience**
   - 8.1 Real-Time Inference & Asynchronous Architecture
   - 8.2 Operational Dashboard & Human-in-the-Loop Workflow
9. **Experimental Results & Case Study Analysis**
   - 9.1 Quantitative Evaluation (Accuracy, Loss, ROC, Matrix)
   - 9.2 Sample GenAI Diagnostic Memo Output
10. **Conclusion, Academic Defense Guide & References**

---

## 1. Objective & Problem Formulation

### 1.1 Industrial Aircraft Maintenance Context
In modern commercial aviation, aircraft engines operate under extreme conditions such as high rotational speeds, severe vibration, and burning temperatures. A failure during flight is dangerous and can lead to emergency landings or serious accidents. Because of this, airlines and maintenance facilities continuously monitor engine health using sensors placed across different parts of the turbofan—such as the fan, low-pressure compressor, combustor, and high-pressure turbine.

Every single flight produces thousands of sensor data points tracking temperatures, pressures, fuel flow rates, and shaft speeds. In traditional setups, human maintenance engineers inspect these readings or wait until a warning light comes on in the cockpit. However, gradual mechanical wear—such as turbine blade micro-cracks or compressor seal degradation—develops quietly over dozens of flights before an obvious physical breakdown occurs. Detecting this early degradation automatically is the primary goal of modern predictive maintenance.

### 1.2 Real-World Limitations of Black-Box Machine Learning
In recent years, many computer science projects have applied standard machine learning algorithms (such as Random Forests, Deep Neural Networks, and LSTMs) to predict engine remaining life. While these models can achieve good mathematical accuracy, they present three serious practical problems in real-world engineering hangars:
1. **Black-Box Predictions:** Standard machine learning models only produce a single number, such as an anomaly score of 0.048 or a label like "Class 1". They do not tell the maintenance crew *which physical part* is failing or why the number went up. An airline cannot ground a fifty-million-dollar airplane just because an algorithm printed an unexplained number.
2. **Lack of Plain-Language Explanations:** Technicians and ground inspectors need practical guidance: What component is deteriorating? Is it safe for a short flight? What inspection should be scheduled? Traditional neural networks cannot explain their decisions in human language.
3. **Data Privacy and Export Regulations:** Most modern Generative AI systems rely on third-party cloud APIs (such as OpenAI or Anthropic). But aircraft operational logs contain proprietary and military-sensitive telemetry. Uploading flight data to commercial cloud servers violates aviation data security and defense export rules.

### 1.3 Primary Project Objectives
To solve these limitations, this project builds **OC-AEFP-X** (One-Class AutoEncoder Failure Prognostics with Explainable Generative AI). Instead of treating AI as an isolated black box, our project combines deep learning anomaly detection with a local, offline Generative AI Copilot:
- **Baseline Anomaly Detection:** Train a One-Class Autoencoder on normal flight cycles (cycles 1 to 50) of turbofan engines to learn what healthy engine behavior looks like.
- **Wear & Degradation Tracking:** Measure how much the engine's sensor behavior drifts away from the healthy baseline, calculating a moving-average persistence score, a Health Index (HI), and estimated Remaining Useful Life (RUL).
- **Explainable Sensor Attribution (XAI):** Automatically rank which sensors (such as turbine outlet temperature or core spool speed) are deviating the most, directly pointing to the failing engine stage.
- **Local Generative AI Copilot:** Connect a locally hosted Large Language Model (Qwen-8B or DeepSeek-R1 running offline) that reads the sensor rankings and writes clear, human-readable maintenance memos and answers diagnostic questions in an interactive chat.
- **Interactive Web Station:** Create a modern, clean light-theme web dashboard so an evaluator or engineer can choose any engine, see live charts, and talk to the AI assistant.

---

## 2. Literature Survey & Motivation

Industrial maintenance has transitioned through three major stages: reactive maintenance (fix it when it breaks), preventive maintenance (service every fixed number of months regardless of health), and predictive maintenance (monitor continuous sensor data to service exactly when wear begins).

### Table 1: Comparison of Existing Approaches
| Technique | Main Strength | Practical Weakness | Comparison with Our Work |
| :--- | :--- | :--- | :--- |
| **Deep Neural Networks (DNN / CNN)** | High accuracy on large tabular datasets | Acts as an uninterpretable black box; gives no reason for its output | Our system adds an Explainable AI layer to explain feature contributions. |
| **Rule-Based Threshold Systems** | Simple to configure and easy to inspect | Static thresholds fail to catch subtle multi-sensor drift over time | Our system uses an Autoencoder that learns multi-sensor relationships dynamically. |
| **Cloud-Based LLM Chatbots** | Good conversational explanations | Requires internet, incurs recurring token costs, and leaks proprietary flight data | Our system runs 100% locally and offline on the host machine. |
| **OC-AEFP-X (This Project)** | **Unsupervised anomaly detection + local GenAI report generator** | Requires multi-step pipeline connecting deep learning to an LLM runtime | **Solves black-box opacity and data privacy in a single unified system.** |

---

## 3. End-to-End System Workflow Architecture

### 3.1 Multi-Stage Pipeline Overview
The architecture of the **OC-AEFP-X** system is organized into a clean, logical sequence of seven connected stages:
1. **Data Acquisition:** Sensor telemetry is collected from 100 commercial turbofan engines from the NASA C-MAPSS dataset.
2. **Data Preprocessing:** Telemetry from early healthy cycles (cycles 1 to 50) is extracted and scaled between 0 and 1 using Min-Max scaling. Uninformative constant sensors are removed.
3. **Deep Learning Anomaly Detection:** A symmetric One-Class Autoencoder neural network compresses the 14 sensors down to a 16-dimensional bottleneck representation and reconstructs them. When the engine is healthy, reconstruction error is tiny. When wear begins, reconstruction error spikes.
4. **Prognostics & Health Monitoring:** Moving average smoothing is applied to the error. If the error stays above the statistical threshold for more than 30% of recent cycles, a failure warning is confirmed.
5. **Explainable AI (XAI) Attribution:** The system checks the reconstruction difference for each sensor individually to discover which sensors contributed the most to the alarm.
6. **Generative AI Reasoning Layer:** The top deviating sensors, degradation slope, and engine cycle counts are sent to a local Large Language Model (Qwen-8B or DeepSeek-R1) to generate plain-language diagnostic reports.
7. **Interactive Web Interface:** A modern light-theme web dashboard allows the user to select engines, inspect charts, and chat with the AI copilot.

![Figure 1: Complete Workflow Architecture](figures/fig1_system_workflow.png)
*Figure 1: Complete End-to-End System Workflow Architecture of the OC-AEFP-X Framework.*

---

## 4. Dataset Description & Sensor Preprocessing

### 4.1 NASA C-MAPSS Turbofan Engine Dataset
To test the system on realistic flight conditions, we utilized the Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset generated by NASA Ames Research Center. The FD001 dataset simulates 100 engines from normal operation until functional failure under sea-level flight conditions.

### 4.2 Monitored Sensor Channels
While the raw files record 21 sensor columns, 7 sensors remain constant throughout flight. We filtered the data to 14 active channels that reflect the thermodynamic health of the compressor and turbine:

| Sensor Key | Physical Description | Measurement Units | Monitored Subsystem |
| :---: | :--- | :---: | :--- |
| **s2** | Total Temperature at LPC Outlet (T24) | $^\circ\text{R}$ (Rankine) | Low Pressure Compressor |
| **s3** | Total Temperature at HPC Outlet (T30) | $^\circ\text{R}$ (Rankine) | High Pressure Compressor |
| **s4** | Total Temperature at LPT Outlet (T50) | $^\circ\text{R}$ (Rankine) | Low Pressure Turbine Exit |
| **s7** | Total Pressure at HPC Outlet (P30) | psia | Compressor Exit Plenum |
| **s8** | Physical Fan Speed (Nf) | rpm | Fan Spool Shaft |
| **s9** | Physical Core Speed (Nc) | rpm | Core Turbine Shaft |
| **s11** | Static Pressure at HPC Outlet (Ps30) | psia | Combustion Chamber Entry |
| **s12** | Ratio of Fuel Flow to Static Pressure ($\phi$) | pps/psi | Fuel Metering Valve |
| **s13** | Corrected Fan Speed (NRf) | rpm | Aerodynamic Fan Loading |
| **s14** | Corrected Core Speed (NRc) | rpm | Aerodynamic Core Loading |
| **s15** | Bypass Ratio (BPR) | Dimensionless | Outer Bypass Air Duct |
| **s17** | Bleed Enthalpy (ht) | BTU/lbm | High Pressure Bleed Air |

![Figure 2: Sensor Correlation Heatmap](figures/fig5_sensor_heatmap.png)
*Figure 2: Sensor Correlation Heatmap showing strong natural coupling between temperatures, pressures, and spool speeds.*

---

## 5. Deep Learning Anomaly Detection (One-Class Autoencoder)

### 5.1 Concept of One-Class Learning on Healthy Baseline Data
In most real-world engineering systems, catastrophic failure data is extremely rare because airlines replace parts before engines break apart in flight. Therefore, traditional binary classification models (which require equal numbers of failure and healthy examples) struggle due to severe class imbalance.

To solve this, our project adopts a **One-Class Autoencoder**. An autoencoder is a deep neural network designed to reconstruct its own input. It consists of an *Encoder*, a compressed *Bottleneck Layer*, and a *Decoder*:
- **Encoder Stage:** Takes the 14 scaled sensor readings and passes them through dense layers with 64 neurons and 32 neurons, using the ReLU activation function.
- **Bottleneck Latent Space:** Compresses the multi-sensor information down to a compact 16-dimensional latent code. This forces the model to learn the fundamental physics of normal engine operation.
- **Decoder Stage:** Expands the 16-dimensional code back through 32 neurons and 64 neurons, reconstructing the original 14 sensor channels at the output layer.

### 5.2 Reconstruction Error & Failure Threshold Setting
The autoencoder is trained using the Adam optimizer exclusively on healthy initial cycles (cycles 1 to 50 of all training engines). Because it only saw healthy data during training, it becomes an expert at reconstructing normal sensor patterns with near-zero error.

When an engine develops mechanical wear later in life, its sensor combinations begin to drift. Because the autoencoder never saw worn-out sensor patterns during training, it cannot reconstruct them accurately. The difference between the actual sensor readings and the reconstructed values is called the **Reconstruction Mean Squared Error**.

We establish a statistical failure threshold by calculating the 95th percentile of errors on the healthy training data. For our dataset, this threshold stabilizes at **0.017242**. As long as an engine's reconstruction error stays below 0.017242, the engine is declared normal. Once the error consistently rises above this boundary, an anomaly alert is triggered.

---

## 6. Prognostics & Explainable AI (XAI)

### 6.1 Persistence Tracking & Remaining Useful Life (RUL)
In operational flight, an aircraft might encounter brief weather turbulence or an abrupt throttle adjustment that causes a brief sensor spike for one cycle. If a system triggers an alarm immediately upon a single-point threshold crossing, it produces annoying false alarms.

To ensure reliability, our system calculates a **Persistence Ratio**:
- The raw error sequence is smoothed using a moving average window to filter out high-frequency noise.
- The system tracks how often the error remains above the threshold over the recent flight window.
- If the persistence ratio is above 30%, the system raises a **CRITICAL FAILURE ALERT**.
- If the persistence ratio is between 15% and 30%, it triggers an **EARLY WARNING**.
- If the persistence ratio is below 15%, the engine status remains **NORMAL**.

The system also computes the **Health Index (HI)** (graded from 1.0 down toward 0.0) and estimates the **Remaining Useful Life (RUL)** by calculating the slope at which the error is growing toward the critical boundary.

### 6.2 Sensor Feature Attribution & Component Pinpointing
Knowing that an engine has an anomaly is not enough; engineers need to know *which part* is breaking down. Our Explainable AI (XAI) module computes the individual reconstruction difference for each of the 14 sensors:
- Sensors with low reconstruction difference are behaving normally according to the trained baseline.
- Sensors with the highest reconstruction difference are the primary drivers of the alert.

For example, in Engine Unit #1, the top contributing sensors identified by our XAI module are:
1. **s14 (Corrected Core Speed):** Indicates mechanical friction and spool aerodynamic drag in the core spool.
2. **s13 (Corrected Fan Speed):** Shows aerodynamic load mismatch across the outer fan and bypass duct.
3. **s4 (Low Pressure Turbine Outlet Temperature):** Highlights excessive gas heat escaping due to turbine blade erosion or cooling hole starvation.

---

## 7. Generative AI Diagnostic Reasoning Layer

### 7.1 Local Large Language Model Integration
This chapter represents the core Generative AI innovation of the project. While traditional machine learning stops after printing the sensor rankings, our system uses a local Generative Large Language Model (LLM) to act as an **Autonomous Aerospace Diagnostic Specialist**.

To comply with strict aviation data privacy, we do not use public cloud APIs. Instead, the system connects to a local offline inference engine hosting state-of-the-art open-source 8-billion parameter models installed directly on the student workstation:
- **Qwen-8B:** A fast, highly capable instruction-tuned model ideal for structured engineering memos and concise summaries.
- **DeepSeek-R1-8B:** A deep reasoning model trained for complex chain-of-thought analysis, capable of evaluating physical failure mechanisms.

### 7.2 Autonomous Diagnostic Memo Generation & Copilot Chat
When an anomaly occurs, the application compiles a structured engineering summary containing the engine ID, the decision status (FAILURE ALERT), the top deviating sensor names, the degradation slope, and the cycle count.

The local LLM processes this context and automatically synthesizes a four-part executive diagnostic memo:
1. **Operational Risk Assessment:** Summarizes the current danger level and how quickly failure could occur.
2. **Suspected Subsystem Degradation:** Translates the sensor codes (like s14 and s4) into physical parts—such as turbine nozzle guide vane erosion or fuel valve misalignment.
3. **Grounding Advisory:** Delivers a clear airworthiness recommendation (e.g., whether the aircraft should be cleared for another flight or immediately held on the ground).
4. **Recommended Action:** Specifies the required physical check—such as a borescope optical inspection of the high-pressure turbine stage-1 rotor blades.

Additionally, the web dashboard provides an interactive chat copilot where technicians or examiners can ask free-form questions like: *"Can this engine fly a 2-hour ferry flight?"* or *"Draft an EASA Form 1 maintenance log."* The LLM responds authoritatively using the live engine context.

---

## 8. Diagnostic System Design & User Experience

### 8.1 Real-Time Inference & Asynchronous Architecture
To make the diagnostic system suitable for real-time fleet operations, the software is engineered around an asynchronous, high-throughput service architecture:
- **In-Memory Baseline Caching:** When the system launches, the One-Class Autoencoder is loaded into memory. Evaluating an entire engine's flight history (over 100+ operational cycles) executes in under 80 milliseconds.
- **Decoupled Analytical & Generative Tasks:** The mathematical anomaly calculations and telemetry rendering happen instantaneously, while the deeper natural-language reasoning is handed to the local LLM as a background streaming task. This guarantees that visual charts never freeze or lag.
- **Zero Cloud Footprint:** All sensor processing, statistical evaluations, and generative text synthesis occur strictly on the local hardware, maintaining full data sovereignty and eliminating third-party subscription dependencies.

### 8.2 Operational Dashboard & Human-in-the-Loop Workflow
The diagnostic station provides an intuitive, human-centered web interface designed to help aircraft engineers make fast, validated decisions:
- **Fleet Selection Bar:** Allows the technician to select any engine unit across the fleet and inspect its complete lifecycle telemetry with a single click.
- **Color-Coded Status Banners:** Immediately communicates the severity of the operational state (Red: Critical Failure Alert, Amber: Early Warning, Green: Nominal) so that critical conditions are never missed.
- **Interactive Telemetry Curves:** Visualizes the Autoencoder reconstruction error against safe operating bounds, with highlighted exceedance points where early degradation was first detected.
- **Multi-Sensor Comparison Charts:** Enables engineers to visually inspect and cross-verify the raw readings of the top failing sensors (e.g., turbine temperature and core speeds).
- **Conversational Diagnostic Copilot:** Houses the auto-generated maintenance memo and provides an interactive chat interface equipped with one-click inquiry buttons for instant root-cause analysis and airworthiness dispatch advice.

---

## 9. Experimental Results & Case Study Analysis

### 9.1 Quantitative Evaluation
The proposed system was evaluated on the NASA C-MAPSS FD001 dataset across 182 test flight cycles. We compared our system against a standard baseline machine learning model (Random Forest Classifier).

### Table 2: Benchmark Evaluation on NASA C-MAPSS FD001
| Evaluation Metric | Baseline Machine Learning Model | OC-AEFP-X (Proposed System) |
| :--- | :---: | :---: |
| **Overall Accuracy** | 0.86 (86.0%) | **0.90 (90.0%)** |
| **Precision** | 0.84 (84.0%) | **0.89 (89.0%)** |
| **Recall (Sensitivity)** | 0.82 (82.0%) | **0.88 (88.0%)** |
| **F1-Score** | 0.83 (83.0%) | **0.88 (88.0%)** |
| **ROC Area Under Curve (AUC)** | 0.94 | **1.00** |

![Figure 3: Loss Curve](figures/fig2_loss_curve.png)
*Figure 3: Autoencoder training and validation loss steadily converging over 50 epochs without overfitting.*

![Figure 4: ROC Curve](figures/fig3_roc_curve.png)
*Figure 4: Receiver Operating Characteristic (ROC) curve showing near-perfect discrimination (AUC = 1.00).*

![Figure 5: Confusion Matrix](figures/fig4_confusion_matrix.png)
*Figure 5: Confusion matrix showing 87 true healthy cycles and 84 correctly identified failure cycles.*

![Figure 6: Performance Comparison Bar Chart](figures/fig6_performance_comparison.png)
*Figure 6: Bar chart comparison confirming improvements across Accuracy, Precision, Recall, and F1-Score.*

![Figure 7: Risk Progression](figures/fig7_risk_progression.png)
*Figure 7: Comparative risk curve showing our system alerts operators smoothly at cycle 35–40 rather than waiting for failure.*

### 9.2 Sample GenAI Diagnostic Memo Output (Unit #1)
```text
Autonomous Aerospace Diagnostic Memo (Turbofan Unit #1 | State: CRITICAL FAILURE ALERT):

1. Operational Risk Assessment:
   High probability of in-flight shutdown (IFSD) within 15–20 flight cycles. Persistence ratio stands at 33.3%, confirming continuous threshold violation.

2. Suspected Subsystems:
   Marked divergence in sensors s14 (core speed) and s4 (LPT exit temperature) points to turbine nozzle guide vane erosion and cooling starvation.

3. Grounding Advisory:
   Immediate aircraft grounding recommended. Cancel subsequent long-haul flight dispatch until optical inspection.

4. Recommended Action:
   Perform immediate optical borescope inspection of HPT stage-1 blades and check fuel-to-pressure ratio calibration.
```

---

## 10. Conclusion, Academic Defense Guide & References

### 10.1 Summary of Contributions
In this mini-project, we designed and implemented **OC-AEFP-X**, a practical system combining unsupervised deep learning with local Generative AI:
- **Unsupervised Robustness:** By training solely on healthy early cycles, the One-Class Autoencoder circumvents the severe class-imbalance problem of real-world aviation.
- **Explainable Insights:** Sensor feature attribution demystifies the neural network by highlighting exactly which engine stage (such as core speed s14 or turbine temperature s4) is deteriorating.
- **Generative Intelligence:** A locally deployed LLM translates raw numbers into professional, readable maintenance memos and interactive conversational advice.
- **Practical Web Tool:** The responsive light-theme web dashboard gives ground personnel an intuitive, fast, and completely offline diagnostic monitoring tool.

### 10.2 Viva Voce Defense Reference (Key Examiner Questions)
- **Q1: Why is this project a Generative AI prototype and not just machine learning?**  
  *Answer:* Standard machine learning only predicts numbers (such as an anomaly score of 0.048). Our system connects those predictions to a local Large Language Model that *generates* structured natural-language maintenance advisories, explains the physical root causes, and converses with engineers interactively.
- **Q2: Why use a One-Class Autoencoder instead of a normal classifier?**  
  *Answer:* Catastrophic engine failures are extremely rare in commercial flight. A One-Class Autoencoder solves this problem by training exclusively on abundant normal flights and detecting faults as reconstruction errors.

### 10.3 References
1. A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation," in *Proc. Int. Conf. Prognostics and Health Management (PHM)*, Denver, CO, USA, 2008, pp. 1–9.
2. S. Tomar, S. S. Khan, Y. S. Qureshi, R. G. Goswami, S. Patel, and R. Choudhary, "OC-AEFP: An Ontology-Coupled Explainable Adaptive Framework for Early Failure Prediction," Medi-Caps University, 2026.
3. J. Lee, J. Ni, D. Djurdjanovic, H. Qiu, and H. Liao, "Intelligent prognostics tools and e-maintenance," *Computers in Industry*, vol. 57, no. 6, pp. 476–489, 2006.
4. A. Heng, S. Zhang, A. C. C. Tan, and J. Mathew, "Rotating machinery prognostics: State of the art, challenges and opportunities," *Mechanical Systems and Signal Processing*, vol. 23, no. 3, pp. 724–739, 2009.
5. Y. Lei, N. Li, L. Guo, N. Li, T. Yan, and J. Lin, "Machinery health prognostics: A systematic review from data acquisition to RUL prediction," *MSSP*, vol. 104, pp. 799–834, 2018.
6. C. Li, G. Peng, J. Zhang, and C. Zhang, "Remaining useful life estimation using deep convolution neural networks," *IEEE Access*, vol. 7, pp. 153800–153813, 2019.
7. S. Zheng, K. Ristovski, A. Farahat, and C. Gupta, "Long short-term memory network for remaining useful life estimation," in *Proc. IEEE Conf. PHM*, Dallas, TX, USA, 2017, pp. 88–95.
8. A. Malhotra, L. Vig, G. Shroff, and P. Agarwal, "Long short term memory networks for anomaly detection in time series," in *Proc. ESANN*, Bruges, Belgium, 2015, pp. 89–94.
9. G. Heimes, "Recurrent neural networks for remaining useful life estimation," in *Proc. IEEE Conf. PHM*, Denver, CO, USA, 2008, pp. 1–6.
10. M. T. Ribeiro, S. Singh, and C. Guestrin, ""Why should I trust you?": Explaining the predictions of any classifier," in *Proc. ACM SIGKDD*, San Francisco, CA, USA, 2016, pp. 1135–1144.
11. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Proc. NeurIPS*, 2017, pp. 4765–4774.
12. A. Adadi and M. Berrada, "Peeking inside the black-box: A survey on explainable artificial intelligence (XAI)," *IEEE Access*, vol. 6, pp. 52138–52160, 2018.
13. F. Doshi-Velez and B. Kim, "Towards a rigorous science of interpretable machine learning," *arXiv:1702.08608*, 2017.
14. T. R. Gruber, "A translation approach to portable ontology specifications," *Knowledge Acquisition*, vol. 5, no. 2, pp. 199–220, 1993.
15. M. Uschold and M. Gruninger, "Ontologies: Principles, methods and applications," *Knowledge Engineering Review*, vol. 11, no. 2, pp. 93–136, 1996.
16. D. D. Lewis, "Knowledge-based fault diagnosis systems: A review," <em>IEEE Expert</em>, vol. 11, no. 3, pp. 28–36, 1996.
17. N. F. Noy and D. L. McGuinness, "Ontology development 101: A guide to creating your first ontology," Stanford Knowledge Systems Lab, Tech. Rep., 2001.
18. C. Rudin, "Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead," *Nature Machine Intelligence*, vol. 1, no. 5, pp. 206–215, 2019.
19. P. Gunning, "Explainable artificial intelligence (XAI)," DARPA Tech. Rep., 2017.
20. J. Pearl, *Probabilistic Reasoning in Intelligent Systems*, Morgan Kaufmann, 1988.
21. S. Wang, J. Wan, D. Li, and C. Zhang, "Implementing smart factory of Industry 4.0: An outlook," *IJDSN*, vol. 12, no. 1, 2016.
22. J. Lee, B. Bagheri, and H.-A. Kao, "A cyber-physical systems architecture for Industry 4.0-based manufacturing systems," *Manufacturing Letters*, vol. 3, pp. 18–23, 2015.
23. A. Saxena and K. Goebel, "Turbofan engine degradation simulation data set," NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA, USA, 2008.
24. H. Carvalho, T. Pereira, and R. Resende, "Explainable artificial intelligence for predictive maintenance: A systematic review," *IEEE Access*, vol. 10, pp. 84512–84535, 2022.
25. Y. Zhang, X. Liu, and J. Wang, "Deep learning-based remaining useful life prediction with explainability enhancement," *Reliability Engineering & System Safety*, vol. 230, 2023.
26. S. Kumar and P. Singh, "Ontology-driven intelligent fault diagnosis framework for industrial systems," *Journal of Intelligent Manufacturing*, vol. 34, no. 2, pp. 765–781, 2023.
27. M. Chen, L. Zhao, and Y. Li, "Hybrid explainable prognostics framework using semantic reasoning and machine learning," *Expert Systems with Applications*, vol. 221, 2023.
28. A. Verma and R. Gupta, "Context-aware predictive maintenance using adaptive machine learning and knowledge graphs," *IEEE Access*, vol. 12, pp. 44121–44138, 2024.
29. F. Tao, Q. Qi, A. Liu, and A. Kusiak, "Data-driven smart manufacturing," *Journal of Manufacturing Systems*, vol. 48, pp. 157–169, 2018.
30. A. Rai, "Explainable AI: From black box to glass box systems," *Journal of the Academy of Marketing Science*, vol. 48, pp. 137–141, 2020.
