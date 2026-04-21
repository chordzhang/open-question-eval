from datasets import Dataset
from ragas.metrics import faithfulness
from ragas import evaluate
import os

# Set OpenAI API key (required for RAGAs metrics that use LLM)
os.environ["OPENAI_API_KEY"] = ""

# Define sample data: questions, answers, and reference contexts
# Two examples demonstrating how to populate the fields (question, answer, contexts) for multiple RAGAs metrics evaluation.
# Note: 'question' is included here for completeness, but faithfulness does NOT use it.
data_samples =  {
    'question': ['Enumerate the possible etiologies of palatally impacted canines.','What anatomic landmarks should be evaluated on a preoperative sinus CT scan?'],
    'answer': ['Possible etiologies of palatally impacted canines include:\n \n 1.  **Insufficient space in the dental arch:** Crowding or lack of adequate space can prevent the canine from erupting into its normal position.\n 2.  **Abnormal eruption path:** The canine may follow a path that leads it palatally due to interference from adjacent teeth (e.g., lateral incisor, first premolar) or soft tissue.\n 3.  **Anodontia or hypodontia:** Missing teeth, particularly the lateral incisor or first premolar, can alter the eruption path of the canine.\n 4.  **Odontomas or other cysts/tumors:** These lesions can physically block the eruption path of the canine.\n 5.  **Ectopic eruption of adjacent teeth:** If adjacent teeth are erupted in an abnormal position, they may deflect the canine palatally.\n 6.  **Genetic factors:** A familial tendency for palatally impacted canines exists, as suggested by the family history in this case.\n 7.  **Surgical trauma:** Previous surgical procedures in the area could potentially affect canine eruption, though this is less common.\n 8.  **Developmental factors:** Abnormalities in tooth development or jaw development may contribute to impacted canines.','When evaluating a preoperative sinus CT scan for implant planning, particularly in the posterior maxilla, several key anatomic landmarks should be assessed:\n \n 1.  **Sinus Floor:** This is critical for determining the amount of residual bone height available for implant placement and bone grafting. Measure the vertical distance from the crestal alveolar bone to the sinus floor.\n 2.  **Sinus Membrane Thickness:** Assess the thickness of the sinus lining membrane. A thin membrane may be more prone to perforation during surgery.\n 3.  **Sinus Ostium Location and Patency:** Identify the natural opening (ostium) of the maxillary sinus. Confirm its patency, as indicated in the case, as this is vital for sinus drainage and health. Obstruction can lead to sinusitis post-operatively.\n 4.  **Sinus Septa:** Look for bony septa within the sinus cavity. These can complicate sinus elevation and grafting procedures. Note their location, size, and proximity to the planned implant site.\n 5.  **Sinus Wall Thickness:** Evaluate the thickness of the sinus walls (medial, lateral, and posterior). Thin walls, especially the buccal wall, may be more susceptible to perforation during implant placement or sinus elevation.\n 6.  **Pneumatization:** Assess the degree of sinus pneumatization (air filling). Significant pneumatization might imply thinner walls or a lower sinus floor.\n 7.  **Relationship to Adjacent Structures:**\n     *   **Nasal Cavity:** Ensure adequate distance from the sinus floor to the nasal cavity floor to avoid potential oral-antral-nasal communications.\n     *   **Infraorbital Nerve Canal:** Verify the position of the infraorbital nerve canal, especially in the anterior maxilla, to prevent nerve injury during implant placement.\n     *   **Maxillary Nerve:** Although less commonly visualized directly on standard sinus CTs, awareness of the location of the maxillary nerve branches is important.\n     *   **Nasopalatine Canal:** Identify the nasopalatine canal, particularly when planning implants in the anterior maxilla, to avoid damage.\n 8.  **Sinus Volume and Shape:** Note the overall volume and shape of the sinus. A concave sinus floor, as mentioned in the case, can influence the surgical approach.\n 9.  **Presence of Sinus Pathology:** Rule out any signs of sinusitis (e.g., membrane thickening, fluid levels, opacification) or other pathologies like cysts or tumors within the sinus cavity.'],
    'contexts' : [['A considerable body of evidence suggests an association between palatally displaced canines and the following factors:\\n \u2022 Severe tooth size and arch length discrepancy.\\n \u2022 Heredity (familial tendency).\\n \u2022 Retained deciduous canines.\\n \u2022 Missing or anomalous lateral incisors.\\n \u2022 Nonresorption deciduous canine roots.\\n \u2022 Trauma.'],['A CT scan should be the standard of care before performing any sinus grafting procedures. Four anatomic landmarks should be evaluated prior to sinus surgery: (1) Patency of natural ostium, to make sure sinus is self-draining; (2) Thickness of sinus membrane or any pathology associated with it (polyp, cyst, inflammation); (3) location of intraosseous anastomosis of posterior superior alveolar artery; and (4) thickness of lateral wall, buccal-lingual dimension of alveolar bone, and initial bone height and quality of alveolar bone.']]
}
dataset = Dataset.from_dict(data_samples)

# Run RAGAs evaluation using the faithfulness metric
score = evaluate(dataset,metrics=[faithfulness])

# Convert evaluation result to pandas DataFrame
score.to_pandas()
score_df = score.to_pandas()

# Define output path for the CSV file
out_path = r''

# Save results to CSV
score_df.to_csv(out_path, index=False)
print('saved to:', out_path)