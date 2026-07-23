import torch
from torch import nn
import torchvision
import tqdm
import torchmetrics
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

class GetData():

    def __init__(self):
        self.training_data=torchvision.datasets.FashionMNIST(
            root="C:/Users/Yusuf/Desktop/torch_practices/Dataset/train",
            train=True,
            transform=torchvision.transforms.ToTensor(),
            download=True
        )
        self.testing_data=torchvision.datasets.FashionMNIST(
            root="C:/Users/Yusuf/Desktop/torch_practices/Dataset/test",
            train=False,
            transform=torchvision.transforms.ToTensor(),
            download=True
        )

        self.dataLoaderTest=torch.utils.data.DataLoader(self.testing_data,batch_size=32,shuffle=True)
        self.dataLoaderTrain=torch.utils.data.DataLoader(self.training_data,batch_size=32,shuffle=True)


    def get_class_names(self):
        return self.training_data.classes
        
class ClassificationModel(nn.Module):

    def __init__(self,input_shape:int, hidden_units:int,output_shape:int):
        super().__init__()
        self.convblock1=nn.Sequential(
            torch.nn.Conv2d(in_channels=input_shape,
                            out_channels=hidden_units,
                            kernel_size=3,
                            padding=1,
                            stride=1)
            ,nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
                      nn.ReLU(),
                      nn.MaxPool2d(2)
                        
        )
        self.convblock2=nn.Sequential(
            torch.nn.Conv2d(in_channels=hidden_units,
                            out_channels=hidden_units,
                            kernel_size=3,
                            padding=1,
                            stride=1)
            ,nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
                      nn.ReLU(),
                      nn.MaxPool2d(2)
                        
        )
        self.classifier=nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units*7*7,out_features=output_shape)
        )

        
    def forward(self,input):
        input=self.convblock1(input)
        input=self.convblock2(input)
        return self.classifier(input)
    

class Train_and_evaluate_model:

    def __init__(self,train_dataloader,test_dataloader,model,epochs):
        self.epochs=epochs
        self.train_dataloader=train_dataloader
        self.test_dataloader=test_dataloader
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.model=model.to(device=self.device)
        self.loss_function=nn.CrossEntropyLoss()
        self.optimizer=torch.optim.Adam(params=self.model.parameters(),lr=0.001)
        self.trained_weights=None
        self.acc=torchmetrics.Accuracy(task='multiclass',num_classes=len(train_dataloader.dataset.classes)).to(device=self.device)
        self.prec=torchmetrics.Precision(task='multiclass',num_classes=len(train_dataloader.dataset.classes)).to(device=self.device)
        self.f1=torchmetrics.F1Score(task='multiclass',num_classes=len(train_dataloader.dataset.classes)).to(device=self.device)
        self.train_loss=[]
        self.test_loss=[]
        self.test_accuracies=[]
        self.test_f1_scores=[]
        self.test_precisions=[]
        

    def train(self):
        for epoch in tqdm(range(self.epochs)):
            self.model.train()
            loss_per_epoch=0
            for batch, (X, y) in enumerate(self.train_dataloader):
                X, y = X.to(self.device), y.to(self.device)
                prediction=self.model(X)
                loss=self.loss_function(prediction,y)
                loss_per_epoch+=loss.to(device='cpu').item()
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            self.train_loss.append(loss_per_epoch/len(self.train_dataloader))
            self.calc_evaluation_metrics()
        self.model.weights=self.model.state_dict()


    def calc_evaluation_metrics(self):
        self.model.eval()
        test_loss=0
        with torch.inference_mode():
            for batch ,(X,y) in enumerate(self.test_dataloader):
                X, y = X.to(self.device), y.to(self.device)
                test_preds=self.model(X)
                test_loss+=self.loss_function(test_preds,y)
                test_preds=torch.softmax(test_preds,dim=1).argmax(dim=1)
                self.acc.update(test_preds, y)
                self.f1.update(test_preds, y)
                self.prec.update(test_preds, y)

            self.test_loss.append(test_loss.to(device='cpu').item()/len(self.test_dataloader)) 
            self.test_accuracies.append(self.acc.compute().item())
            self.test_precisions.append(self.prec.compute().item())
            self.test_f1_scores.append(self.f1.compute().item())

            self.acc.reset()
            self.f1.reset()
            self.prec.reset()


    def visualize(self):
        plt.figure(figsize=(16, 10))
        plt.subplot(2, 2, 1)
        plt.plot(range(self.epochs), self.train_loss, label="Train Loss", marker='o', linewidth=2)
        plt.plot(range(self.epochs), self.test_loss, label="Test Loss", marker='o', linewidth=2, color='red')
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.title("Loss Values")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.subplot(2, 2, 2)
        plt.plot(range(self.epochs), self.test_accuracies, label="Test Accuracy", marker='s', color='green', linewidth=2)
        plt.xlabel("Epochs")
        plt.ylabel("Accuracy")
        plt.title("Test Data Accuracy")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.subplot(2, 2, 3)
        plt.plot(range(self.epochs), self.test_precisions, label="Test Precision", marker='^', color='purple', linewidth=2)
        plt.xlabel("Epochs")
        plt.ylabel("Precision")
        plt.title("Test Data Precision")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.subplot(2, 2, 4)
        plt.plot(range(self.epochs), self.test_f1_scores, label="Test F1-Score", marker='D', color='orange', linewidth=2)
        plt.xlabel("Epochs")
        plt.ylabel("Test Data F1-Score")
        plt.title("Test Data F1-Score")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.tight_layout()
        plt.show()


    def __call__(self):
        self.train()
        self.visualize()


class Main:
    def __init__(self,epochs):
        self.epochs=epochs
    def __call__(self):
        dataClass=GetData()
        train_data_loader=dataClass.dataLoaderTrain
        test_data_loader=dataClass.dataLoaderTest
        model=ClassificationModel(input_shape=1,hidden_units=16,output_shape=10)
        Trainer=Train_and_evaluate_model(train_dataloader=train_data_loader,test_dataloader=test_data_loader,model=model,epochs=self.epochs)
        Trainer()

    
if __name__ =='__main__':
    test_=Main(10)
    test_()
    

        


        



#readme , venv, dataset taşınacak... daha sonra repoya atılacak
        
        
        




            


