from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    DATABASE_URL: str
    INTERNAL_SERVICE_TOKEN: str = ''
    
    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
