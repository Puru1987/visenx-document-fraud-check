AWS Lambda Deployment Guide
This guide explains how to deploy the ID Document Fraud Detection API to AWS Lambda using Container Images.

Prerequisites
AWS CLI installed and configured.
Docker installed.
1. Create an ECR Repository
Create a repository in Amazon Elastic Container Registry (ECR) to store your Docker image.

aws ecr create-repository --repository-name fraud-detection-api --region us-east-1
2. Login to ECR
Authenticate Docker to your ECR registry. Replace 123456789012 with your AWS Account ID.

aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 123456789012.dkr.ecr.us-east-1.amazonaws.com
3. Build the Image
Build the Docker image using the 
Dockerfile.lambda
 file.

docker build -t fraud-detection-api -f Dockerfile.lambda .
4. Tag and Push
Tag the image with your ECR repository URI and push it.

docker tag fraud-detection-api:latest 123456789012.dkr.ecr.us-east-1.amazonaws.com/fraud-detection-api:latest
docker push 123456789012.dkr.ecr.us-east-1.amazonaws.com/fraud-detection-api:latest
5. Create Lambda Function
Go to the AWS Lambda Console.
Click Create function.
Select Container image.
Name: FraudDetectionAPI.
Container image URI: Select the image you just pushed.
Architecture: x86_64.
Memory: Increase to at least 2048 MB (PyTorch needs memory).
Timeout: Increase to 30 seconds (Cold starts can be slow).
6. Test
Once deployed, you can test it via the Lambda console or configure a Function URL / API Gateway to expose it publicly.

Payload Format (for Function URL)
Since we are using Mangum (FastAPI adapter), the event format must match API Gateway proxy integration.

