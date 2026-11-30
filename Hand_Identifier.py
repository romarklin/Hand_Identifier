from collections import Counter, deque
import math
import random
import time
import cv2
import numpy as np

GESTES_VALIDES = ("Pierre", "Papier", "Ciseaux")


def estimer_nb_doigts(contour, mask, roi_draw):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, max_val, _, centre_paume = cv2.minMaxLoc(dist)

    if max_val < 10:
        return 0

    cx, cy = centre_paume
    cv2.circle(roi_draw, (cx, cy), 6, (255, 0, 255), -1)
    cv2.circle(roi_draw, (cx, cy), int(max_val), (255, 0, 255), 1)

    pts = contour.reshape(-1, 2)
    if len(pts) < 10:
        return 0

    distances = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    seuil_doigt = max_val * 1.9

    n = len(distances)
    fenetre = max(5, n // 40)
    pics = []

    for i in range(n):
        d_curr = distances[i]
        if d_curr < seuil_doigt:
            continue

        est_max = True
        for offset in range(-fenetre, fenetre + 1):
            if offset == 0:
                continue
            if distances[(i + offset) % n] > d_curr:
                est_max = False
                break

        if est_max:
            px, py = int(pts[i][0]), int(pts[i][1])
            if all(math.hypot(px - qx, py - qy) > max_val * 0.75 for qx, qy in pics):
                pics.append((px, py))

    for px, py in pics:
        cv2.circle(roi_draw, (px, py), 6, (0, 255, 0), -1)
        cv2.line(roi_draw, (cx, cy), (px, py), (0, 255, 255), 1)

    return len(pics)


def classifier_nbre_doigts(nb_doigts):
    if nb_doigts <= 1:
        return "Pierre"
    if nb_doigts == 2:
        return "Ciseaux"
    if nb_doigts >= 4:
        return "Papier"
    return None


def determiner_vainqueur(joueur, ordi):
    if joueur == ordi:
        return "Egalite !"
    victoires = {
        ("Pierre", "Ciseaux"),
        ("Ciseaux", "Papier"),
        ("Papier", "Pierre"),
    }
    return "Tu gagnes la manche !" if (joueur, ordi) in victoires else "L'ordinateur gagne !"


def geste_stabilise(historique):
    valides = [g for g in historique if g in GESTES_VALIDES]
    if not valides:
        return None
    geste_majoritaire, count = Counter(valides).most_common(1)[0]
    if count >= max(3, len(valides) // 2 + 1):
        return geste_majoritaire
    return None


cap = cv2.VideoCapture(0)
kernel = np.ones((5, 5), np.uint8)

LOWER_YCRCB = np.array([0, 133, 77], dtype=np.uint8)
UPPER_YCRCB = np.array([255, 173, 127], dtype=np.uint8)

historique_gestes = deque(maxlen=10)
score_joueur = 0
score_ordi = 0
egalites = 0

etat = "ATTENTE"  # "ATTENTE", "COMPTE_A_REBOURS", "RESULTAT"
debut_compte = 0.0
duree_compte = 2.4  # décompte(3, 2, 1) --> 2.4 secondes

dernier_coup_joueur = "-"
dernier_coup_ordi = "-"
dernier_resultat = "Appuiller sur ESPACE pour jouer"

while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    x1, y1 = int(w * 0.50), int(h * 0.15)
    x2, y2 = int(w * 0.90), int(h * 0.80)
    roi = frame[y1:y2, x1:x2]

    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, LOWER_YCRCB, UPPER_YCRCB)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    geste_brut = None
    nb_doigts = 0
    if contours:
        main_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(main_contour) > 3000:
            cv2.drawContours(roi, [main_contour], -1, (255, 200, 0), 2)
            nb_doigts = estimer_nb_doigts(main_contour, mask, roi)
            geste_brut = classifier_nbre_doigts(nb_doigts)

    historique_gestes.append(geste_brut)
    geste_actuel = geste_stabilise(historique_gestes)

    # Gestion des états de la partie
    if etat == "COMPTE_A_REBOURS":
        ecoule = time.time() - debut_compte
        restant = duree_compte - ecoule
        if restant > 0:
            chiffre = max(1, int(np.ceil(restant / (duree_compte / 3.0))))
            cv2.putText(
                frame, f"Prepare ton geste : {chiffre}", (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2
            )
        else:
            coup_ordi = random.choice(GESTES_VALIDES)
            dernier_coup_ordi = coup_ordi
            if geste_actuel is None:
                dernier_coup_joueur = "Non reconnu"
                dernier_resultat = "Geste non reconnu - manche annulee"
            else:
                dernier_coup_joueur = geste_actuel
                dernier_resultat = determiner_vainqueur(geste_actuel, coup_ordi)
                if "Tu gagnes" in dernier_resultat:
                    score_joueur += 1
                elif "ordinateur" in dernier_resultat:
                    score_ordi += 1
                else:
                    egalites += 1
            etat = "RESULTAT"

    # Affichage HUD
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    info_main = f"Main : {geste_actuel or '...'} ({nb_doigts} doigts)"
    cv2.putText(frame, info_main, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)

    score_txt = f"Joueur: {score_joueur} | Ordi: {score_ordi} | Egalites: {egalites}"
    cv2.putText(frame, score_txt, (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    if etat != "COMPTE_A_REBOURS":
        cv2.putText(
            frame,
            f"Dernier coup -> Joueur: {dernier_coup_joueur} | Ordi: {dernier_coup_ordi}",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 0),
            2,
        )
        cv2.putText(
            frame, dernier_resultat, (20, 165),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2
        )

    cv2.putText(
        frame,
        "ESPACE: Jouer | R: Reset | ESC/Q: Quitter",
        (20, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (200, 200, 200),
        2,
    )

    cv2.imshow("Pierre - Papier - Ciseaux (OpenCV)", frame)
    cv2.imshow("Masque peau", mask)

    key = cv2.waitKey(5) & 0xFF
    if key == 27 or key == ord("q"):
        break
    if key in (32, 13) and etat != "COMPTE_A_REBOURS":
        debut_compte = time.time()
        etat = "COMPTE_A_REBOURS"
    elif key in (ord("r"), ord("R")):
        score_joueur = 0
        score_ordi = 0
        egalites = 0
        dernier_coup_joueur = "-"
        dernier_coup_ordi = "-"
        dernier_resultat = "Scores reinitialises - Appuie sur ESPACE"
        etat = "ATTENTE"

cap.release()
cv2.destroyAllWindows()