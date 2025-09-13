Linear Regression

Q: What are the pros and cons of using the normal equation to solve for the weights in linear regression as opposed to using gradient descent?

Answer 

When I compare the normal equation and gradient descent, I see them as two very different ways of solving the same problem.

The normal equation is elegant because it gives a direct, exact solution:

θ=(XTX)−1XTy

I like it because you don’t have to worry about hyperparameters like the learning rate or whether the model will converge. For small datasets, this feels almost magical — if I have just a couple of features and a few hundred samples, the solution comes out instantly, no iterations required.

But the drawback is scalability. The normal equation requires inverting a matrix, which becomes painfully slow and memory-heavy as the number of features grows. For example, if I had 10,000 features, computing 
(XTX)−1
I would be extremely costly and maybe even impossible on a normal laptop.

On the other hand, gradient descent doesn’t give me the answer in one shot, but it’s way more practical for larger datasets. It works by taking small iterative steps to minimize error. At first, it might feel slower because it has to run through many updates, but it scales beautifully. I can train on datasets with thousands of features or millions of rows without ever worrying about matrix inversion.

In my own results, this trade-off is clear. The loss plots I generated (like for LinReg1 and LinReg2) show the model steadily improving step by step as gradient descent updates the weights. This is exactly how gradient descent behaves — instead of jumping to the solution, it gradually converges.

So, if I summarize from my perspective:

I would use the normal equation when the dataset is small and I want a fast, exact solution.

I’d go with gradient descent when I’m dealing with bigger or high-dimensional data, where scalability really matters.




Logistic Regression

Q: Why is the softmax function used in multi-class logistic regression (Hint: the model itself produces logits)?

Answer
When I trained my logistic regression models, I noticed that the raw outputs from the model (the logits) weren’t very interpretable. They’re just arbitrary numbers — some positive, some negative — and on their own, they don’t tell me the probability of a class.

The softmax function fixes this. It converts those raw logits into a proper probability distribution, where everything is between 0 and 1 and the values add up to 1 across all classes. For example, if the model gives logits like [2.0, 1.0, 0.1], softmax transforms them into [0.62, 0.23, 0.15]. Now I can say, “Okay, the model thinks Class 0 has a 62% chance, Class 1 has 23%, and Class 2 has 15%.”

This is also what made my plots possible. In the decision region plots for LogReg1 and LogReg2, the colors separating the regions come directly from the probabilities computed by softmax. Without softmax, I would just have raw scores, and there would be no way to decide which region “belongs” to which class.

The same applies to the confusion matrices I included. Those only make sense because the model, through softmax, gave me clear probabilities that I could turn into class predictions. If I only had logits, the results would look random and wouldn’t map neatly onto probabilities or decision boundaries.

So, in short, softmax is what turns the logistic regression model into something meaningful and interpretable. It’s the bridge between raw outputs and actual probabilities, and it’s the reason my visualizations look clean and informative instead of just being a bunch of arbitrary numbers.