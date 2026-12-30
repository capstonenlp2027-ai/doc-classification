from app import create_app
from app.config import Config

app = create_app()

if __name__ == "__main__":
    # use_reloader=False avoids loading ML models twice once NLP modules are added.
    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
        use_reloader=False,
    )
