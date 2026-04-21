Objective of project:
Build a system that processes patient symptoms or clinical notes and returns:

A concise summary
Extracted key medical entities
Possible condition suggestions (not diagnosis)

Constraints:

Must not claim to replace clinicians
Should provide explainable outputs
Must handle unstructured text input

Data is collected from huggingFace hub (AGBonnet/augmented-clinical-notes) for clinical notes and Symptom-Based Health Assessment [SBHA] Dataset for Healthcare NLP (https://doi.org/10.6084/m9.figshare.30871808) for patient symptoms. 
SBHA has 10,897 rows and ACN has 4,482,148 rows

