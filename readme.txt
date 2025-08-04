# Readme.txt

## Project: Movie Recommendation Systems (RS1 & RS2)

### Data Preparation:
Before running RS1 and RS2, you should preprocess your dataset:

python data_preprocessing.py


This will generate:
- `final_data.csv`: cleaned and feature-engineered dataset.
- `train_data.csv`: training dataset.
- `test_data.csv`: test dataset.

### Running RS1 (Hybrid Recommender System):

For existing user recommendations:

python rs1.py --user_id <USER_ID> 

Example:

python rs1.py --user_id 100 
python rs1.py --user_id 123


Cold-start recommendations (without user history):

python rs1.py --gender 1 --age_group '25-34' --occupation 10

python rs1.py --gender 1 --age_group '25-34' 

python rs1.py --gender 0


### Running RS2 (Advanced Recommender System - Knowledge Graph & Embeddings):

For existing user recommendations:

python rs2.py --user_id <USER_ID> 

Example:

python rs2.py --user_id 100 
python rs2.py --user_id 123


Cold-start recommendations:

python rs2.py --gender 1 --age_group '25-34' --occupation 10 --preferred_genres 'Action' 'Comedy' 

Example:

python rs2.py --gender 0 --age_group '18-24' --preferred_genres 'Romance' 'Drama' 
`

### Evaluation:
Evaluate both RS1 and RS2:

python run_eval.py


This script calculates NDCG@N and Novelty@N for both recommenders.

### Files Overview:
- `data_preprocessing.py`: Data preparation script.
- `rs1.py`: Conventional hybrid recommender.
- `rs2.py`: Advanced recommender system using GAT and embeddings.
- `run_eval.py`: Evaluation script for recommender systems.


