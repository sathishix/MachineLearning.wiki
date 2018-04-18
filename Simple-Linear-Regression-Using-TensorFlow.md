After finishing  4 day training on ML and DL training, I thought to solve a simple and unrealistic problem to understand  Linear Regression using Tensor flow.

Based on my previous post related to correlation between cryptocurrency, I thought of experimenting  Line Regression using  same dataset.

 

# Data Points:

Using the collected data points which represents two values - an OUTCOME( BitCoin Price)  and INFLUENCING FEATURE (Etherum Price)

ML can be used to discover the relationship (the ‘best-fit prediction line’ in the chart below), such that given a feature value that is not part of the data points can predict the outcome  (the intersection between the feature value and the prediction line.

 

What is the Bitcoin Price when ETC price is $135 ? Influence feature=135  Outcome=170

![1](https://github.com/sathishix/MachineLearning/blob/master/images/BTCvsETC.jpg?raw=true)

# Some Maths: 

By plotting the original data points ,we can assume which degree polynomial equation can be selected for linear model.  

A Polynomial is an expression consisting of variables and coefficients, that involves only the operations of addition, subtraction, multiplication, and non-negative integer exponents of variables

Names are assigned to Polynomial based on the degree(sum of exponents of the variable)

 

Degree 0 Constant 
Degree 1 linear 
Degree 2 quadratic 
Degree 3 cubic 
Degree 4 quartic 
Degree 5 quintic 
Degree 6 sextic 
Degree 7 septic 

![2](https://github.com/sathishix/MachineLearning/blob/master/images/Polynomialwiki.jpg?raw=true)

# Selection of model : 

To predict using ML, we need to choose a model which best fit on the collected data points. For the above problem, lets choose Linear Model

Linear Model is  represented as ,

       y=W.x + b

Where :  x= Etherum Price
         y= BitCoin Price

To tweak the model to best fit  data points , we tweak W to change the gradient and b to change the position.

If  W1 < W2 < W3

![3](https://github.com/sathishix/MachineLearning/blob/master/images/Gradient.png?raw=true)


If  b1< b2<b3

![4](https://github.com/sathishix/MachineLearning/blob/master/images/Position.png?raw=true)

# Defining Cost Function :

To determine which model is best cost function  should be minimum. We define cost function as best-fit line mathematically.  

For this model, least-min squared (squared of the difference between actual and predicted outcome) will be used.

![5](https://github.com/sathishix/MachineLearning/blob/master/images/LeastMin.jpg?raw=true)

One of the process performed in ML is minimizing the Cost function, which is repeat and rinse process (Training) to find minimum point i.e best  of W and b.  This process is called Gradient Descent.

 

# Creating Linear model in Tensorflow:

 

I leveraged Googles Colaboratory, to implement Tensorflow without installing it on my Local.  For more information, https://colab.research.google.com/notebooks/welcome.ipynb

 

Placeholder : Represents entry point to feed data into model

Variable : Store intermediary results

 

# Model linear regression y = Wx + b


For above equation, x will be placeholder  and W & b will be variable


      x = tf.placeholder(tf.float32, [None, 1])

      W = tf.Variable(tf.zeros([1,1]))

      b = tf.Variable(tf.zeros([1]))

      product = tf.matmul(x,W)

      y = product + b

 

 

# Cost function :

     y'= tf.placeholder(tf.float32, [None, 1])

  --Cost function sum((y'-y)**2)

    cost = tf.reduce_mean(tf.square(y'-y))

 

# Gradient Descent:

0.0000001 is the size of the ‘step’ we take in the direction of steepest gradient each time perform a training step and this is also called learning rate.

  --Parameters

     learning_rate = 0.0000001

     training_epochs = 1000

  --Training using Gradient Descent to minimize cost

     train_step = tf.train.GradientDescentOptimizer(learning_rate).minimize(cost)

 

# Training the Model::

Training involves performing gradient descent a pre-determined number of times( training_epochs = 1000 ).

    sess = tf.Session()
    init = tf.initialize_all_variables()
    sess.run(init)

    for epoch in range(training_epochs):
  
    for i in range(steps[0]-1):
      xs=np.array([[ETC[i]]])
      ys=np.array([[BTC[i]]])
    
  
     --Train Data
      feed ={x: xs, y_: ys}
      sess.run(train_step, feed_dict=feed)

    --Display logs per epoch step
     if (epoch+1) % display_step == 0:
      c = sess.run(cost, feed_dict=feed)
      print("Epoch:", '%04d' % (epoch+1), "cost=", "{:.9f}".format(c), \
          "W=", sess.run(W), "b=", sess.run(b))
  
  
     print("Optimization Finished!")
     training_cost = sess.run(cost, feed_dict=feed)
     print("Training cost=", training_cost, "W=", sess.run(W), "b=", sess.run(b), '\n')

 

# Output of the Training :

 

We could see from below results, by taking 0.00001 step size each time in the direction of steepest  gradient  for 1000 steps to minimize the cost.  Based on provided data points, learning rate and threshold  

 

     Training cost=45637.58 

     W=12.47

     b=34.77

 

('Epoch:', '0050', 'cost=', '60642.714843750', 'W=', array([[12.634733]], dtype=float32), 'b=', array([1.8587873],dtype=float32))

('Epoch:', '0100', 'cost=', '59750.960937500', 'W=', array([[12.6256]], dtype=float32), 'b=', array([3.6921537],dtype=float32))

('Epoch:', '0150', 'cost=', '58871.406250000', 'W=', array([[12.616553]], dtype=float32), 'b=', array([5.513834],dtype=float32))

('Epoch:', '0200', 'cost=', '58003.917968750', 'W=', array([[12.607531]], dtype=float32), 'b=', array([7.323978],dtype=float32))

('Epoch:', '0250', 'cost=', '57148.179687500', 'W=', array([[12.598597]], dtype=float32), 'b=', array([9.122844],dtype=float32))

('Epoch:', '0300', 'cost=', '56304.230468750', 'W=', array([[12.589708]], dtype=float32), 'b=', array([10.910191],dtype=float32))

('Epoch:', '0350', 'cost=', '55471.902343750', 'W=', array([[12.580861]], dtype=float32), 'b=', array([12.686136],dtype=float32))

('Epoch:', '0400', 'cost=', '54650.863281250', 'W=', array([[12.572086]], dtype=float32), 'b=', array([14.451047],dtype=float32))

('Epoch:', '0450', 'cost=', '53840.914062500', 'W=', array([[12.563355]], dtype=float32), 'b=', array([16.205187],dtype=float32))

('Epoch:', '0500', 'cost=', '53041.886718750', 'W=', array([[12.5546665]], dtype=float32), 'b=', array([17.948668],dtype=float32))

('Epoch:', '0550', 'cost=', '52254.343750000', 'W=', array([[12.546069]], dtype=float32), 'b=', array([19.679926],dtype=float32))

('Epoch:', '0600', 'cost=', '51478.000000000', 'W=', array([[12.537527]], dtype=float32), 'b=', array([21.39939],dtype=float32))

('Epoch:', '0650', 'cost=', '50712.078125000', 'W=', array([[12.52901]], dtype=float32), 'b=', array([23.108583],dtype=float32))

('Epoch:', '0700', 'cost=', '49956.207031250', 'W=', array([[12.520546]], dtype=float32), 'b=', array([24.808014],dtype=float32))

('Epoch:', '0750', 'cost=', '49210.730468750', 'W=', array([[12.512147]], dtype=float32), 'b=', array([26.496712],dtype=float32))

('Epoch:', '0800', 'cost=', '48475.433593750', 'W=', array([[12.5038]], dtype=float32), 'b=', array([28.174927],dtype=float32))

('Epoch:', '0850', 'cost=', '47750.839843750', 'W=', array([[12.495503]], dtype=float32), 'b=', array([29.84123],dtype=float32))

('Epoch:', '0900', 'cost=', '47036.703125000', 'W=', array([[12.487255]], dtype=float32), 'b=', array([31.495907],dtype=float32))

('Epoch:', '0950', 'cost=', '46332.160156250', 'W=', array([[12.479094]], dtype=float32), 'b=', array([33.140648],dtype=float32))

('Epoch:', '1000', 'cost=', '45637.597656250', 'W=', array([[12.470949]], dtype=float32), 'b=', array([34.774452],dtype=float32))

Optimization Finished!

**('Training cost=', 45637.598, 'W=', array([[12.470949]], dtype=float32), 'b=', array([34.774452], dtype=float32), '\n')**

By using above co-efficient on the linear equation y=Wx+b, we predict the y values.

 

 

# Plotting the Linear Model :

 

   --Graphic display

    plt.plot(ETC, BTC, 'ro', label='Original data')

    plt.plot(ETC, (sess.run(W) * ETC + sess.run(b))[0], label='Fitted line')

    plt.legend()

    plt.show()

![6](https://github.com/sathishix/MachineLearning/blob/master/images/Plot.jpg?raw=true)


Above graph shows original data vs best fitted line based on the cost function calculated. Based on the plot we can conclude its not the best fit line. By changing different learning rate, we could look for better co-efficient (w & b). 

 

From the data points generated we can judge there is no linear relationship exists between BTC and ETC, but understanding purpose Linear model was selected.

Tensor Flow Code is available at [GitHub](https://github.com/sathishix/Cryptocurrency-Correlation/blob/master/LinearRegression_Using_Tensorflow.ipynb)
