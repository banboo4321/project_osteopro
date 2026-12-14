import os
from datetime import datetime

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get('OSTEOPRO_DB_PATH') or os.path.join(BASE_DIR, 'osteopro.db')

Base = declarative_base()


class Patient(Base):
    __tablename__ = 'patients'

    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    gender = Column(String(10), default='')
    age = Column(Integer, nullable=True)
    record_no = Column(String(50), default='', index=True)
    fracture_history = Column(String(20), default='无')
    created_at = Column(DateTime, default=datetime.utcnow)

    examinations = relationship('Examination', back_populates='patient', cascade='all, delete-orphan')


class Examination(Base):
    __tablename__ = 'examinations'

    id = Column(Integer, primary_key=True)
    patient_id = Column(Integer, ForeignKey('patients.id'), nullable=False)
    exam_date = Column(DateTime, default=datetime.utcnow)
    t10_file = Column(String(255), default='')
    t11_file = Column(String(255), default='')
    t12_file = Column(String(255), default='')
    operator = Column(String(100), default='')
    created_at = Column(DateTime, default=datetime.utcnow)

    patient = relationship('Patient', back_populates='examinations')
    results = relationship('Result', back_populates='examination', cascade='all, delete-orphan')


class User(Base):
    __tablename__ = 'users'

    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    display_name = Column(String(100), default='')
    role = Column(String(20), default='doctor')
    created_at = Column(DateTime, default=datetime.utcnow)
    last_login = Column(DateTime, nullable=True)


class Result(Base):
    __tablename__ = 'results'

    id = Column(Integer, primary_key=True)
    examination_id = Column(Integer, ForeignKey('examinations.id'), nullable=False)
    bmd = Column(Float, nullable=False)
    t_score = Column(Float, nullable=True)
    z_score = Column(Float, nullable=True)
    conclusion = Column(String(50), default='')
    classification_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    examination = relationship('Examination', back_populates='results')


def classify_t_score(t_score):
    if t_score <= -2.5:
        return '骨质疏松'
    if t_score <= -1.0:
        return '骨量减少'
    return '正常'


engine = create_engine(
    f'sqlite:///{DB_PATH}',
    connect_args={'check_same_thread': False},
)
SessionLocal = sessionmaker(bind=engine)


def init_db():
    # A write transaction serializes startup and rolls back the table rebuild on failure.
    with engine.begin() as connection:
        connection.exec_driver_sql('BEGIN IMMEDIATE')
        Base.metadata.create_all(connection)
        columns = connection.exec_driver_sql('PRAGMA table_info(results)').mappings().all()
        if not any(column['name'] == 'classification_json' for column in columns):
            connection.exec_driver_sql('ALTER TABLE results ADD COLUMN classification_json TEXT')
        if any(column['name'] in ('t_score', 'z_score') and column['notnull'] for column in columns):
            connection.exec_driver_sql('ALTER TABLE results RENAME TO results_before_nullable_scores')
            Result.__table__.create(connection)
            column_names = ', '.join(Result.__table__.columns.keys())
            connection.exec_driver_sql(
                f'INSERT INTO results ({column_names}) '
                f'SELECT {column_names} FROM results_before_nullable_scores'
            )
            connection.exec_driver_sql('DROP TABLE results_before_nullable_scores')


def seed_admin_if_empty():
    from werkzeug.security import generate_password_hash
    import secrets

    session = SessionLocal()
    try:
        if session.query(User).count() == 0:
            password = secrets.token_urlsafe(6)
            session.add(User(
                username='admin',
                password_hash=generate_password_hash(password),
                display_name='系统管理员',
                role='admin',
            ))
            session.commit()
            return password
        return None
    finally:
        session.close()
