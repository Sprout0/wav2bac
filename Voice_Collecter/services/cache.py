"""
Sober Anchor 메모리 캐시.

predict.py와 upload.py가 동일한 캐시 인스턴스를 공유하기 위해
별도 모듈로 분리합니다. 서버 프로세스 수명 동안 유지됩니다.

사용:
    from Voice_Collecter.services.cache import anchor_cache
    anchor_cache[speaker_id] = anchors_dict   # 저장
    del anchor_cache[speaker_id]              # 무효화
"""

# speaker_id → sober_anchors_dict
anchor_cache: dict = {}
