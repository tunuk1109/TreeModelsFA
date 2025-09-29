import uvicorn
from fastapi import FastAPI
from api.text import ag_news
from api.image import mnist, fashion
from api.audio import gtzan



comb_app = FastAPI(title='CombinationOfModels')


comb_app.include_router(ag_news.ag_news_app)
comb_app.include_router(mnist.mnist_app)
comb_app.include_router(fashion.fashion_app)
comb_app.include_router(gtzan.gtzan_app)



if __name__  == '__main__':
    uvicorn.run(comb_app, host='127.0.0.1', port=8000)