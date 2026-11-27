Methodology — NeuraHack 2026

1. Project Overview

This project was developed by Team LarpTheory for the NeuraHack 2026 Preliminary NLP Challenge.

The objective was to develop a Natural Language Processing (NLP) system capable of analyzing Bangladeshi SMS and chat messages and classifying them according to their message categories, associated scam techniques, and recommended actions.

The system also generates a confidence score for each prediction.

2. Problem Statement

Messages exchanged through SMS and digital communication platforms can contain different types of content, including legitimate notifications, misleading offers, impersonation attempts, and fraudulent requests.

The challenge involved developing a machine learning pipeline that could identify relevant patterns in message text and produce structured predictions.

The prediction task involved three main components:

Label classification: Assigning a message to one of the six available categories.

Technique classification: Identifying applicable scam techniques (T1–T6).

Action classification: Predicting the recommended action category.

3. Development Approach

Our development process involved experimentation and iterative improvements.

The main stages included:

Exploring the provided training data and understanding the classification task.

Preparing and processing text data.

Experimenting with different NLP feature extraction and representation approaches.

Training classification models.

Evaluating model performance using validation techniques.

Improving the training pipeline through controlled experiments.

Generating predictions in the required competition submission format.

4. Text Processing

Text preprocessing was used to improve consistency and prepare messages for model input.

Depending on the final implementation, preprocessing included Unicode normalization and handling of unusual or inconsistent text characters.

The system was designed to work with the multilingual characteristics of Bangladeshi messages, including Bangla, English, and Banglish.

5. Feature Representation and Model Development

The development process explored different ways of representing text numerically so that machine learning models could learn useful patterns.

These experiments included:

Traditional text-based feature extraction.

Transformer-based text representations.

Comparison of different classification approaches.

Separate prediction tasks for message labels, techniques, and actions.

The final model configuration and preprocessing details are documented in the accompanying notebook.

6. Training Data and Augmentation

The provided labelled training data was used as the primary source for model development.

Additional synthetic training examples were explored as part of the experimentation process.

Synthetic examples were intended to improve coverage of different message patterns and classification categories.

All synthetic examples were treated as training data, not as independent validation data.

No test-set labels or pseudo-labels were used for training.

7. Validation and Evaluation

Validation was used to compare model configurations and assess their performance.

The development process considered:

Classification performance across different categories.

Performance consistency across validation splits.

Potential overlap between training and validation examples.

The effects of synthetic training examples.

Prediction consistency across the different classification tasks.

Validation results should be interpreted cautiously because the labelled dataset was limited.

8. Competition Inference

The final pipeline was designed to process the competition test data and generate predictions in the required CSV format.

The submission included:

id

label

techniques

action

confidence

The inference pipeline incorporated output validation to check the required columns, prediction ranges, missing values, and ID consistency.

Test data was used for authorized final inference, not for model fitting, pseudo-labelling, or validation-based model selection.

9. Tools and Technologies

The project used a combination of:

Python

Kaggle Notebooks

Pandas and NumPy

Scikit-learn

NLP and transformer-related libraries

AI-assisted development tools

Exact library versions and model identifiers should be taken from the final execution environment and notebook.

10. Limitations

Some limitations of this project include:

A relatively small labelled training dataset.

Limited examples for certain classification categories.

The possibility of overfitting during model selection.

Synthetic training examples may not fully represent real-world message diversity.

Validation performance may not perfectly reflect performance on unseen messages.

11. Learning Outcomes

NeuraHack 2026 provided our team with practical experience in:

Understanding NLP classification problems.

Building and debugging machine learning pipelines.

Experimenting with different text representation techniques.

Evaluating models and interpreting validation results.

Working with Kaggle competition environments.

Maintaining reproducibility and data integrity.

Collaborating under time constraints.

12. Team

Team: LarpTheory
Event: NeuraHack 2026
Project: NLP-based message classification system

This document describes the development methodology. For the exact final model configuration, preprocessing implementation, training parameters, and reproducibility instructions, refer to the accompanying final notebook.