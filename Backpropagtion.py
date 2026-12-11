
# UNDERSTANDING BACKPROPAGATION


## suppose
# we want target of 1.3
target = 1.3
print("The targeted value is ", target)
## inputs are

x = 2.0
y = 1.3

# and the final equation is
z = output = x * y # which repersent the neuron
# remember our target is 1.3
print("The actual value is", z) # but here we get z = 2.6 , which is not the actual value
# now the question is how can we get the actual value
# we can get it in the respective of loss
# how to find the loss , fundamentally it is something like
loss = (target - output) ** 2
print("The previous loss we got is " ,loss) # the old loss is 1.6900000000002

# here we have this much loss , but how can we minimize the loss
# look we cannot change the target , but we can do changes in output,
# since the output is dependent on x and y
# so slight change in x and do something
# to find the gradient of x wrt of loss

def x_gradient(target,x,y):
    dl_dx = 2 * (target - output) * - y
    return dl_dx
calling = x_gradient(target, x, y)
x_gradient = calling
def y_gradient(target, x, y):
    dl_dy = 2 * (target - output) * -x
    return dl_dy

calling2 = y_gradient(target, x, y)
y_gradient = calling2

learning_rate = lr = 0.1
#dl_dx = -2 * (target - output) * y
# let do slight change in x
def optimizer_x(old_x,lr,x_gradient):
    new_x = old_x - lr * x_gradient
    return new_x
optimized_x = optimizer_x(x,lr,x_gradient)

print('The new optimized value for x is ', optimized_x)

## lets do slight change in y
old_y = y = 1.3
def optimizer_y(old_y,lr,y_):
    new_y = old_y - lr * y_gradient
    return new_y
optimized_y = optimizer_y(y,lr,y_gradient)
print("The new optimized value of y is", optimized_y)
# now lets put the value of optimized x into the loss and see the diff between old loss and new loss
new_z = new_output = optimized_x * optimized_y
new_loss = (target - new_output) ** 2
print("The new loss we got is" , new_loss) # new_loss is 0.7406323
# note we only changes x not y.
# so let's derive the for y

