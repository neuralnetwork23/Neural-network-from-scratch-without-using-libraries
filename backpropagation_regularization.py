# Backpropagation with regularization

x = 0.7
y = 0.8
target = 0.21
z = output = x * y
loss = (target - z) ** 2
print("Early loss",loss)
def x_gradient(target, x,y):
    dl_dx = -2*(target - output) * y
    return dl_dx

dl_dx = x_gradient(target,x,y)

# optimizer without weight decay

learning_rate = lr = 0.1

def optimized_x(x,lr,dl_dx):
    new_x = x - lr * dl_dx
    return new_x
new_optimized_x = optimized_x(x,lr,dl_dx)
print("The optimizer without decaying is", new_optimized_x)


# optimizer with weight decay
strength = 0.1
def weight_decayed_optimizer(x,lr,dl_dx,strength):
    new_x = x - lr *(dl_dx + strength*x)
    return new_x

decayed_x_optimizer = weight_decayed_optimizer(x,lr,dl_dx,strength)
print("The optimizer with decaying is", decayed_x_optimizer)


# right now we won't do again these stuffs for y and y optimizer we keep it as it is tst.
# our main motive to see the loss difference on optimizer with decaying and without decaying

# without decaying
new_z_without_decaying = new_optimized_x * y
print("The new z we got by using without decaying optimizer is", new_z_without_decaying)
loss = (target - new_z_without_decaying) ** 2
print("new loss", loss)


# with decaying
new_z_with_decaying = decayed_x_optimizer * y
print("The new z we got by using with decaying optimizer is", new_z_with_decaying)
loss = (target - new_z_with_decaying) ** 2
print("Latest loss", loss)


