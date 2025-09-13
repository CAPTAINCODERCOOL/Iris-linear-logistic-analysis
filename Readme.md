How to Run the Project
To reproduce my results, please follow these steps:
1.	Delete old results
o	Remove the existing artifacts/ folder (this is where plots, saved models, and logs are stored).
o	This ensures that fresh results are generated when running the notebooks.
2.	Run the Regression Tasks
o	Open and run the notebook: regression_tasks.ipynb.
o	This will:
	Train all 4 regression models.
	Perform multi-output regression.
	Generate plots of training loss.
	Save results (MSE values, weight differences for regularization, plots) into the artifacts/ folder.
o	You can also view all plots and results directly inside the notebook cells.
3.	Run the Classification Tasks
o	Open and run the notebook: classification_tasks.ipynb.
o	This will:
	Train logistic regression classifiers on the three feature variants.
	Generate decision region plots (for 2D features) and confusion matrices (for all features).
	Save results (plots, accuracy scores) into the artifacts/ folder.
4.	Check Outputs
o	Final results (plots, JSON/NPZ files, confusion matrices) can be found in:
	The notebook outputs (regression_tasks.ipynb and classification_tasks.ipynb)
	The artifacts/ folder, which contains all generated artifacts.
