from mangum import Mangum
from api import app

# Entry point for AWS Lambda
handler = Mangum(app)
