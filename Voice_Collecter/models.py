from sqlalchemy import Column, Integer, String, Float, TIMESTAMP, text
from Voice_Collecter.database import Base


class AudioMetadata(Base):
    """연구용 데이터 수집 테이블 (데이터 기여하기)"""
    __tablename__ = "audio_metadata"

    id = Column(Integer, primary_key=True, index=True)
    file_path = Column(String(255), nullable=False)
    speaker_id = Column(String(50), nullable=False)
    state_label = Column(Integer, nullable=False)
    sentence_id = Column(String(10), nullable=False)
    rep_count = Column(Integer, nullable=False)
    gender = Column(String(10))
    age = Column(Integer)
    created_at = Column(TIMESTAMP, server_default=text('CURRENT_TIMESTAMP'))


class ServiceVoice(Base):
    """서비스용 기준 음성 테이블 (지금 측정하기 → 정상 음성 등록)"""
    __tablename__ = "service_voices"

    id = Column(Integer, primary_key=True, index=True)
    file_path = Column(String(255), nullable=False)
    speaker_id = Column(String(50), nullable=False, index=True)
    sentence_id = Column(String(10), nullable=False)
    rep_count = Column(Integer, nullable=False)
    created_at = Column(TIMESTAMP, server_default=text('CURRENT_TIMESTAMP'))


class ServiceUser(Base):
    """서비스용 사용자 고유 정보 테이블 (맞춤형 임계점 저장)"""
    __tablename__ = "service_users"

    speaker_id = Column(String(50), primary_key=True, index=True)
    personalized_threshold = Column(Float, nullable=False)
    created_at = Column(TIMESTAMP, server_default=text('CURRENT_TIMESTAMP'))
