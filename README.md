#  Bank Customer Support AI Agent

A smart, service-oriented end-to-end artificial intelligence system for classifying and handling bank customer complaints. The project demonstrates a complete and professional development process—ranging from data research and balancing, through training a deep neural network for intent recognition, to integrating a Large Language Model (LLM) for generating personalized responses.

## System Architecture & n8n Workflow

The system analyzes and handles customer inquiries through an automated visual workflow. The diagram below illustrates the n8n architecture, incorporating webhook triggers, memory management, LLM integration, and dedicated data-retrieval tools:

![n8n AI Agent Workflow](assets/WORKFlew.png)


##  System Workflow

The system analyzes and handles customer inquiries through the following stages:
1. **Intent Classification:**
   * **Baseline Model:** Initially, the system was implemented using a classical machine learning model (Logistic Regression combined with TF-IDF), achieving an 84% accuracy.
   * **Deep Learning (Transformers):** To achieve deeper contextual understanding, classification was upgraded to a DistilBERT-based transformer neural network. The model underwent fine-tuning on a dataset of approximately 245,000 complaints (following class balancing via oversampling), achieving a high accuracy of 93%.
2. **Policy Lookup:** The system automatically identifies the category assigned to the complaint and retrieves the bank's internal policies and handling procedures for it.
3. **Dynamic Response Generation (LLM Orchestrator):** The system combines the inquiry with the bank's policy and invokes the GPT-3.5-turbo language model (via OpenAI API) to formulate a polite, precise, and professional response to the customer.
4. **Audit & Logging:** Every stage of horns handling process is documented in a log file (`agent_logs.log`) to maintain complete transparency and control.

---

##  Project Structure

```text
bank-customer-support-agent/
│
├── agent_code/                # Agent code and logs
│   ├── agent.py               # Main Python script running the chain
│   └── agent_logs.log         # System audit trail
│
├── model_files/               # Deep learning NLP model files
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── training_args.bin
│
├── notebooks/                 # Research and model training directory
│   └── training.ipynb         # Jupyter Notebook for training and evaluation
│
├── requirements.txt           # Project dependencies and libraries
├── .env                       # Environment variables and API keys (excluded from Git)
├── .gitignore                 # Prevents uploading sensitive and unnecessary files
├── README.md                  # English documentation
└── README_HE.md               # Hebrew documentation and project overview (Read more in Hebrew: [README_HE.md](./README_HE.md))

## 📊 NLP Model Performance Comparison
The development process included a comparison between a classical model and an advanced neural network:

| Model | Approach | Final Accuracy | F1 Score | Training Time |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | Bag of Words (TF-IDF) | 84.0% | 0.86 | A few seconds |
| **DistilBERT** | Deep Learning (Transformers) | **93.0%** | **0.93** | ~24 minutes |

---

## 🔬 Model Training & Research

This section focuses on the critical phase of model research and training, covering neural network architecture definitions, data vectorization, and advanced tooling integration to optimize system performance.

### 1. Data Preparation & Vectorization
Before feeding data into the model, a preprocessing pipeline converts raw text into numerical representations that the neural network can process:
* Tokenization and sequence segmentation.
* Generation of semantic vectors (embeddings) to capture the contextual meaning of various terms from the corpus.

### 2. Neural Network Architecture & Training Process
Managed through leading deep learning libraries, this process includes:
* **Network Construction:** Defining layers, activation functions, and learning mechanics.
* **Transformer Integration:** Utilizing attention-based architectures (`Attention Mechanisms`) to efficiently process complex context in long texts.
* **Hyperparameter Tuning:** Establishing learning rates, batch sizes, and epochs to achieve optimal accuracy and prevent overfitting.

### 3. Advanced Model Integration
To streamline the research workflow, we leveraged environments allowing the loading of pre-trained models and customized fine-tuning tailored to our system requirements, accompanied by continuous monitoring of loss and accuracy metrics throughout training.

---

##  Prerequisites & Setup

To download and run this project locally, follow these steps:

### 1. Clone the Repository
Use the following Git command to download the files:
```bash
git clone <URL_TO_REPOSITORY>
cd bank-customer-support-agent

### 2. Install Dependencies
Open a terminal in the project directory and install the required dependencies using pip:
```bash
pip install -r requirements.txt

### 3. Configure Environment Variables
Create a `.env` file in the project root and define the necessary environment variables (such as your API key):
```env
API_KEY=your_api_key_here


##  Running the Agent
1. Open the project in VS Code.
2. Navigate into the `agent_code` directory.
3. Run the Python script:
   ```bash
   python agent.py

You can test the file functionality by calling the `run_agent(message="Enter customer inquiry here")` function at the end of the script.

4. The complete system audit trail will be written and updated in real-time in the `agent_logs.log` file.

### Model Weights Notice
Due to file size limits on GitHub, the model weights file (`model_files/model.safetensors`) is not included in this repository. 
Please download/place the model weights file into the `model_files/` directory before running the agent.
