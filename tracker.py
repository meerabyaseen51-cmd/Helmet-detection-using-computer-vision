import numpy as np
from collections import deque

class ImprovedTracker:
    def __init__(self,
                 iou_thresh=0.35,
                 dist_thresh=160,
                 max_gap=20,
                 min_hits=8,
                 new_track_conf=0.50,
                 no_helmet_ids=None):
        self.iou_thresh = iou_thresh
        self.dist_thresh = dist_thresh
        self.max_gap = max_gap
        self.min_hits = min_hits
        self.new_track_conf = new_track_conf
        self.no_helmet_ids = no_helmet_ids if no_helmet_ids is not None else {1}
        self.tracks = []
        self.next_id = 0

    def _iou(self, a, b):
        ix1 = max(a[0], b[0])
        iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2])
        iy2 = min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / (area_a + area_b - inter + 1e-6)

    def _centroid(self, box):
        return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    def _dist(self, a, b):
        ca, cb = self._centroid(a), self._centroid(b)
        return ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5

    def _predict_box(self, track, frame_idx):
        box = track['last_box']
        vel = track.get('velocity')
        if vel is None:
            return box
        gap = min(frame_idx - track['last_frame'], 3)
        dx, dy = vel
        return (box[0] + dx * gap, box[1] + dy * gap,
                box[2] + dx * gap, box[3] + dy * gap)

    def _dynamic_dist_thresh(self, track):
        vel = track.get('velocity')
        if vel is None:
            return self.dist_thresh
        speed = (vel[0] ** 2 + vel[1] ** 2) ** 0.5
        return min(self.dist_thresh * (1.0 + speed / 40.0), self.dist_thresh * 1.8)

    def _get_recent_class_history(self, track, window=30):
        """Get class distribution from recent frames only"""
        recent_votes = track.get('recent_votes', [])
        if not recent_votes:
            # Fallback to all votes
            return track['cls_votes']
        
        # Only consider last 'window' frames
        recent_window = recent_votes[-window:]
        recent_counts = {}
        for cls_id in recent_window:
            recent_counts[cls_id] = recent_counts.get(cls_id, 0) + 1
        return recent_counts

    def update(self, detections, frame_idx):
        active = [t for t in self.tracks
                  if frame_idx - t['last_frame'] <= self.max_gap]

        dets = sorted(detections, key=lambda d: d[5], reverse=True)

        matched_track_ids = set()
        results = []

        for det in dets:
            det_box = det[:4]
            cls_id = int(det[4])
            conf = float(det[5])

            best_score = -1.0
            best_track = None

            for t in active:
                if t['id'] in matched_track_ids:
                    continue

                pred_box = self._predict_box(t, frame_idx)
                dyn_thresh = self._dynamic_dist_thresh(t)
                d = self._dist(det_box, pred_box)

                if d > dyn_thresh:
                    continue

                iou = self._iou(det_box, pred_box)

                if iou < self.iou_thresh and d > dyn_thresh * 0.6:
                    continue

                dist_score = 1.0 - (d / dyn_thresh)
                score = iou * 0.60 + dist_score * 0.40

                # Add class consistency bonus
                recent_classes = self._get_recent_class_history(t, window=10)
                if recent_classes:
                    most_recent_cls = max(recent_classes, key=recent_classes.get)
                    if cls_id == most_recent_cls:
                        score += 0.1  # Bonus for consistent class

                if score > best_score:
                    best_score = score
                    best_track = t

            if best_track is not None:
                old_cx, old_cy = self._centroid(best_track['last_box'])
                new_cx, new_cy = self._centroid(det_box)
                gap = max(1, frame_idx - best_track['last_frame'])

                new_vx = (new_cx - old_cx) / gap
                new_vy = (new_cy - old_cy) / gap
                old_vel = best_track.get('velocity') or (0, 0)
                alpha = 0.6
                best_track['velocity'] = (
                    alpha * new_vx + (1 - alpha) * old_vel[0],
                    alpha * new_vy + (1 - alpha) * old_vel[1],
                )

                best_track['last_box'] = det_box
                best_track['last_frame'] = frame_idx
                best_track['hits'] += 1
                best_track['cls_votes'][cls_id] = (
                    best_track['cls_votes'].get(cls_id, 0) + 1
                )
                best_track['max_conf'] = max(best_track['max_conf'], conf)
                
                # Store recent class history
                if 'recent_votes' not in best_track:
                    best_track['recent_votes'] = []
                best_track['recent_votes'].append(cls_id)
                # Keep last 50 frames
                if len(best_track['recent_votes']) > 50:
                    best_track['recent_votes'] = best_track['recent_votes'][-50:]

                # FIX: Update class_confidence as running average on every frame
                # (previously sirf track creation pe set hoti thi, baad ke frames ignore hote the)
                if 'class_confidence' not in best_track:
                    best_track['class_confidence'] = {}
                if cls_id not in best_track['class_confidence']:
                    best_track['class_confidence'][cls_id] = conf
                else:
                    best_track['class_confidence'][cls_id] = (
                        best_track['class_confidence'][cls_id] * 0.7 + conf * 0.3
                    )

                matched_track_ids.add(best_track['id'])
                results.append((best_track['id'], *det_box, cls_id))

            else:
                if conf >= self.new_track_conf:
                    too_close = False
                    recent_tracks = [t for t in self.tracks
                                     if frame_idx - t['last_frame'] <= self.max_gap * 2]
                    for t in recent_tracks:
                        pred_box = self._predict_box(t, frame_idx)
                        if self._dist(det_box, pred_box) < self.dist_thresh * 0.85:
                            too_close = True
                            break

                    if not too_close:
                        new_track = {
                            'id': self.next_id,
                            'last_box': det_box,
                            'last_frame': frame_idx,
                            'hits': 1,
                            'cls_votes': {cls_id: 1},
                            'max_conf': conf,
                            'velocity': None,
                            'recent_votes': [cls_id],
                            'class_confidence': {cls_id: conf},
                        }
                        self.tracks.append(new_track)
                        results.append((self.next_id, *det_box, cls_id))
                        self.next_id += 1

        return results

    def get_final_counts(self):
        with_helmet = 0
        without_helmet = 0

        for t in self.tracks:
            if t['hits'] < self.min_hits:
                continue
            if t['max_conf'] < 0.45:
                continue

            # Use weighted voting (recent frames matter more)
            recent_votes = t.get('recent_votes', [])
            
            if recent_votes:
                # Give more weight to recent frames
                weighted_votes = {}
                for idx, cls_id in enumerate(recent_votes):
                    # Linear decay: recent frames get higher weight
                    weight = (idx + 1) / len(recent_votes)
                    weighted_votes[cls_id] = weighted_votes.get(cls_id, 0) + weight
                
                # Apply confidence scores — now using up-to-date running averages
                for cls_id, conf in t.get('class_confidence', {}).items():
                    if cls_id in weighted_votes:
                        weighted_votes[cls_id] *= (0.8 + conf * 0.4)
                
                dominant_cls = max(weighted_votes, key=weighted_votes.get)
                
                # Confidence threshold — if too uncertain, use fallback
                total_weight = sum(weighted_votes.values())
                dominant_weight = weighted_votes[dominant_cls]
                confidence_ratio = dominant_weight / total_weight if total_weight > 0 else 0
                
                if confidence_ratio < 0.6:  # Uncertain case
                    # Use simple majority from recent votes as fallback
                    simple_counts = {}
                    for cls_id in recent_votes[-20:]:  # Last 20 frames
                        simple_counts[cls_id] = simple_counts.get(cls_id, 0) + 1
                    dominant_cls = max(simple_counts, key=simple_counts.get)
            else:
                # Fallback to old method
                votes = t['cls_votes']
                dominant_cls = max(votes, key=votes.get)

            # Final classification
            if dominant_cls in self.no_helmet_ids:
                without_helmet += 1
            else:
                with_helmet += 1

        return with_helmet, without_helmet

    def reset(self):
        self.tracks = []
        self.next_id = 0