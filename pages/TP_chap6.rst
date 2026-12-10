🏋️ Travaux Pratiques 6 : Détection d'Objets
==============================================

.. slide::

Sur cette page se trouvent des exercices de TP sur le Chapitre 6. Ils sont classés par niveau de difficulté suivant :

.. discoverList::
    * Facile : 🍀
    * Moyen : ⚖️
    * Difficile : 🌶️

.. slide::

🍀 Exercice 1 : Détection avec présence/absence - CNN Custom vs YOLO
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Dans cet exercice, vous allez créer un dataset où certaines images contiennent votre objet et d'autres non. Vous comparerez ensuite un modèle CNN custom avec YOLO, avec et sans augmentation de données.

**Objectif :** Maîtriser la détection d'objets avec gestion des cas négatifs (images sans objet) et comparer les approches custom vs YOLO.

**Matériel nécessaire :**

- Votre smartphone ou webcam
- Un objet à détecter (cube, cylindre, balle, tasse, etc.)
- Environnement varié pour les prises de vue

**Partie A : Création du dataset (100 images avec objet, 40 sans objet)**

**Consigne :** Écrire un programme qui :

.. step::
    1) Prend une vidéo :
    
    - Avec l'objet visible, variez les angles, distances et orientations,
    - et avec le même environnement SANS l'objet.

.. step::
    2) Extrait les frames de la vidéo.

.. step::
    3) Annote les images au format YOLO :
    
    - Créer les dossiers ``dataset/images/`` et ``dataset/labels/``
    - Pour les images AVEC l'objet : créer un fichier .txt avec le format ``class_id x_center y_center width height`` (normalisé 0-1)
    - Pour les images SANS l'objet : pas de boîte, donc un fichier .txt vide ou pas de fichier .txt

.. warning::

   ⚠️ **Label Studio n'exporte que les images validées**

   Pour chaque image SANS l'objet, cliquez quand même sur *Submit*, sans dessiner de boîte : elle sera exportée avec un fichier .txt vide. Sinon, elle n'est pas exportée et votre dataset n'aura aucune image sans l'objet.

.. step::
    4) (optionnel) Vérifie le dataset.


**Questions Partie A :**

.. step::
    5) Pourquoi est-il crucial d'avoir des images sans l'objet dans le dataset ?

.. step::
    6) Que se passerait-il si on entraînait uniquement sur des images positives (avec l'objet) ?

.. step::
    7) Quel ratio présence/absence est optimal ? (70/30, 80/20, 50/50 ?)


**Astuce Partie A :**

.. spoiler::
    .. discoverList::
        1. Les exemples négatifs évitent les faux positifs (détections fantômes sur fond vide).
        2. Sans images négatives (sans l'objet), le modèle détecte toujours quelque chose même sur fond vide.
        3. Un ratio 70/30 ou 60/40 (avec objet / sans objet) est généralement optimal.
        4. Image sans boîte = fichier .txt vide ou absent = image négative pour YOLO (il apprend à ne rien détecter). Vérifiez que l'export Label Studio contient bien toutes vos frames.

**Résultat attendu Partie A :**

- Dataset de ~140 images : 100 avec objet, 40 sans objet
- Structure correcte : ``dataset/images/`` et ``dataset/labels/``
- Fichiers .txt au format YOLO : une ligne par objet, vides pour les images sans objet

.. slide::

**Partie B : CNN Custom avec gestion de l'objectness**

**Consigne :** Écrire un programme qui :

.. step::
    1) Implémente une architecture CNN simple pour la détection que vous devez proposer.

.. step::
    2) Crée un Dataset PyTorch pour charger les images et labels YOLO.

.. step::
    3) Implémente la loss personnalisée pour la détection que vous devez proposer.      

.. step::
    4) Entraîne le modèle SANS augmentation pendant 60 epochs.

.. step::
    5) Sauvegarde le modèle de la dernière epoch dans ``best_model_no_aug.pth``.

.. step::
    6) Implémente une fonction d'évaluation avec métriques (TP, FP, TN, FN, IoU).

**Astuce Partie B :**

.. spoiler::
    .. discoverList::
        1. **Architecture CNN** : Votre CNN doit prédire 5 valeurs : ``[has_object, x_center, y_center, width, height]``. Sortie finale avec ``nn.Sigmoid()`` pour borner entre 0 et 1. Proposez une architecture simple, construite comme au chapitre 5 avec deux blocs ``nn.Sequential`` : un bloc ``convolutions`` (3-4 couches de convolution + pooling) puis un bloc de couches ``nn.Linear`` dont la dernière est ``nn.Linear(nb_entrees, 5)``.
        2. **Dataset PyTorch** : Pour les images SANS objet (pas de .txt), retournez ``target = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0])``. Pour les images AVEC objet, parsez le fichier .txt et retournez ``target = torch.tensor([1.0, x_c, y_c, w, h])``.
        3. **Loss combinée** : BCE (Binary Cross Entropy) pour has_object (classification binaire), MSE (Mean Squared Error) pour bbox (régression). Utilisez un masque ``mask = target_obj > 0.5`` pour ne calculer loss_bbox QUE sur les images avec objet présent.
        4. **Entraînement** : Adam optimizer avec lr=1e-4, batch_size=4 ou 8, 60 epochs. Ne gardez pas le modèle de plus petite validation loss : cette loss dépend presque uniquement de la BCE, qui remonte dès que le modèle est trop sûr de lui sur quelques images, alors que la localisation continue de s'améliorer. Sauvegardez le modèle de la dernière epoch avec ``torch.save(model.state_dict(), 'best_model_no_aug.pth')``.
        5. **Évaluation (IoU)** : Pour calculer l'IoU, convertissez YOLO (x_c, y_c, w, h) en coordonnées (x_min, y_min, x_max, y_max) avec ``x_min = x_c - w/2``, puis calculez l'intersection et l'union des rectangles.
        6. **Métriques** : TP = GT a objet ET pred > threshold ET IoU > 0.5, FP = GT sans objet ET pred > threshold, TN = GT sans objet ET pred ≤ threshold, FN = GT a objet ET pred ≤ threshold.
        7. **Threshold de détection** : Threshold bas (0.3) → plus de détections → +recall, -precision. Threshold haut (0.8) → moins de détections → +precision, -recall. Optimal généralement autour de 0.5-0.6.
        8. **Split du dataset** : 70% train, 15% validation, 15% test. Utilisez ``torch.utils.data.random_split()`` pour diviser le dataset de manière reproductible.

**Résultat attendu Partie B :**

- Modèle CNN custom entraîné (sauvegardé dans ``best_model_no_aug.pth``)
- Accuracy sur le test set : variable d'un entraînement à l'autre avec si peu d'images (≈ 78 % dans notre exécution)
- Mean IoU : ≈ 0.58 sur les images où le cube est détecté
- Les erreurs viennent surtout de la localisation (boîtes avec un IoU < 0.5), rarement de la présence ou de l'absence du cube

.. slide::

**Partie C : YOLO11 sans augmentation - Comparaison**

**Consigne :** Écrire un programme qui :

.. step::
    1) Organise le dataset pour YOLO avec **le même split train/val/test que le CNN custom** (section 8.1 du cours), puis crée le fichier ``dataset.yaml`` (section 8.2 du cours) :

    .. code-block:: yaml

       # data_cube/dataset.yaml
       path: /chemin/absolu/vers/data_cube
       train: train.txt
       val: val.txt
       test: test.txt
       names: ['nom_label']

    ⚠️ Les images de test ne doivent jamais servir à l'entraînement : sinon, les métriques sur le test set sont faussement bonnes.

.. step::
    2) Entraîne YOLO11 sur le dataset.

.. step::
    3) Évalue YOLO11 sur le test set avec les mêmes métriques que le CNN custom.

.. step::
    4) Compare les résultats dans un tableau comme par exemple :

    .. code-block:: python

       # TODO: Afficher tableau comparatif
       # +------------+---------------+-------------+
       # | Métrique   | CNN Custom    | YOLO11      |
       # +------------+---------------+-------------+
       # | Accuracy   | XX.XX%        | XX.XX%      |
       # | Precision  | XX.XX%        | XX.XX%      |
       # | Recall     | XX.XX%        | XX.XX%      |
       # | Mean IoU   | 0.XXXX        | 0.XXXX      |
       # | FPS        | X.X           | XX.X        |
       # | Params     | 3.3M          | 2.6M        |
       # +------------+---------------+-------------+

**Questions Partie C :**

.. step::
    5) Quel modèle est le plus rapide en inférence ? Le plus précis ?

.. step::
    6) Pourquoi YOLO est-il meilleur malgré moins de paramètres ?


**Astuce Partie C :**

.. spoiler::
    .. discoverList::
        1. YOLO apprend automatiquement à ne rien détecter sur les images sans .txt
        2. Mesurez le temps d'inférence des deux modèles sur les mêmes images (avec ``time.time()``) : un petit CNN peut être plus rapide que YOLO, qui doit en plus trier des centaines de boîtes candidates (NMS)
        3. YOLO bénéficie du pré-entraînement sur COCO (80 classes, 118 000 images d'entraînement, voir la section 7.4 du cours)
        4. Transfer learning : YOLO a déjà appris des filtres qui détectent des motifs génériques (contours, textures)
        5. YOLO est préférable (précision, robustesse, communauté)
        6. Ultralytics applique des augmentations **par défaut** : pour un entraînement vraiment sans augmentation, passez ``mosaic=0, fliplr=0, hsv_h=0, hsv_s=0, hsv_v=0, translate=0, scale=0`` à ``model.train``
        7. Avec très peu d'images de validation, ``best.pt`` peut correspondre à une epoch du tout début, où les boîtes sont bien placées mais avec une confiance très faible : vérifiez les détections, et utilisez ``last.pt`` (dernière epoch) si besoin

**Résultat attendu Partie C :**

Exemple obtenu sur notre dataset (125 images, dont 18 images de test, les mêmes pour les deux modèles) :

- YOLO11 : aucune erreur sur le test set, IoU moyen ≈ 0.93 (localisation très précise)
- CNN custom : accuracy ≈ 78 %, IoU moyen ≈ 0.58 (aucun cube manqué, mais 4 cubes mal placés sur 12)
- Vitesse : le CNN custom est le plus rapide (≈ 420 images/s contre ≈ 105 pour YOLO sur GPU, chargement des images compris)
- YOLO est le plus précis, surtout pour la localisation


.. slide::

**Partie D : Augmentation de données - Comparaison finale**

**Consigne :** Écrire un programme qui :

.. step::
    1) Crée un dataset augmenté avec rééquilibrage :

    .. code-block:: python

       import torchvision.transforms as T
       import random

       class AugmentedYOLODataset(YOLODetectionDataset):
           """Dataset avec augmentation adaptée à la détection :
           même chargement que YOLODetectionDataset."""

           def __init__(self, images_dir, labels_dir, classes_file, augment=False):
               super().__init__(images_dir, labels_dir, classes_file)
               self.augment = augment
               # TODO: Ajouter les transformations d'augmentation
               # self.color_jitter = T.ColorJitter(brightness=0.3, contrast=0.3)

           def horizontal_flip(self, image, boxes):
               """Miroir horizontal de l'image (tenseur C×H×W)
               et des boîtes [x1, y1, x2, y2] en pixels."""
               image = T.functional.hflip(image)
               # copie : l'annotation d'origine reste intacte
               boxes = boxes.clone()
               # x1' = 224 - x2 et x2' = 224 - x1 (image.shape[2] = largeur = 224)
               boxes[:, [0, 2]] = image.shape[2] - boxes[:, [2, 0]]
               return image, boxes

           def __getitem__(self, idx):
               # img : tenseur 3×224×224 ; target['boxes'] : [N, 4] en pixels
               img, target = super().__getitem__(idx)
               # TODO: Si self.augment :
               #   - 50 % des images : miroir horizontal (image ET target['boxes'])
               #   - 80 % des images : color jitter
               return img, target

.. step::
    2) Rééquilibre le dataset (dupliquer les images sans objet pour avoir 50/50).

.. step::
    3) Entraîne le CNN custom AVEC augmentation :

    .. code-block:: python

       # TODO: Créer AugmentedYOLODataset avec augment=True pour train
       # TODO: Entraîner avec les mêmes hyperparamètres que dans la partie B
       # TODO: Comparer train loss et val loss (vérifier overfitting réduit)
       # TODO: Sauvegarder dans 'best_model_with_aug.pth'

.. step::
    4) Entraîne YOLO AVEC augmentation.

.. step::
    5) Compare les 4 modèles finaux :

    .. code-block:: python

       # TODO: Charger les 4 modèles
       # TODO: Évaluer sur le MÊME test set
       # TODO: Afficher tableau comparatif complet
       # +-------------------+---------------+---------------+-------------+-------------+
       # | Métrique          | CNN No Aug    | CNN + Aug     | YOLO11      |YOLO11 + Aug |
       # +-------------------+---------------+---------------+-------------+-------------+
       # | Accuracy          | XX.XX%        | XX.XX%        | XX.XX%      |XX.XX%       |
       # | Precision         | XX.XX%        | XX.XX%        | XX.XX%      |XX.XX%       |
       # | Recall            | XX.XX%        | XX.XX%        | XX.XX%      |XX.XX%       |
       # | Mean IoU          | 0.XXXX        | 0.XXXX        | 0.XXXX      |0.XXXX       |
       # | Gap Train/Val (%) | XX            | XX            | XX          | XX          |
       # +-------------------+---------------+---------------+-------------+-------------+


**Questions Partie D :**

.. step::
    6) L'augmentation améliore-t-elle les performances du CNN custom ?

.. step::
    7) Le gap train/val est-il réduit avec l'augmentation ?

.. step::
    8) Pourquoi l'augmentation seule ne suffit pas à rattraper YOLO ?

.. step::
    9) Quelle est l'importance du rééquilibrage (50/50) ?


**Astuce Partie D :**

.. spoiler::
    .. discoverList::
        1. L'augmentation réduit souvent l'overfitting (gap train/val plus petit), mais pas toujours : avec très peu d'images, elle peut aussi rendre l'apprentissage plus difficile pour un petit CNN
        2. Le rééquilibrage évite le biais : sans lui, le modèle détecte trop souvent
        3. YOLO reste supérieur car il combine pré-entraînement + architecture optimisée
        4. Miroir horizontal : seules les abscisses changent ; y, la largeur et la hauteur des boîtes sont inchangés
        5. Augmentation adaptée détection : éviter rotations fortes (change orientation objet)
        6. Color jitter OK car n'affecte pas les coordonnées spatiales
        7. La validation et le test ne doivent pas être augmentés : créez un dataset avec ``augment=True`` pour l'entraînement et un avec ``augment=False``, puis appliquez ``random_split`` aux deux avec la même graine (comme dans l'exercice 4 du TP 5), ou réutilisez les indices du découpage de la partie B (``train_dataset.indices``) avec ``torch.utils.data.Subset``. Rééquilibrez **après** le découpage, et seulement le train

**Résultat attendu Partie D :**

Exemple obtenu sur notre dataset (même test set de 18 images pour les 4 modèles) :

- CNN sans augmentation : accuracy ≈ 78 %, IoU moyen ≈ 0.58
- CNN avec augmentation : **pas meilleur** (accuracy ≈ 78 %, IoU moyen ≈ 0.57) : avec seulement 66 images d'entraînement contenant un cube, ce petit CNN n'arrive pas à profiter de l'augmentation
- YOLO11, avec ou sans augmentation : aucune erreur sur le test set, IoU moyen ≈ 0.93-0.94, gap train/val quasi nul
- Conclusion : l'augmentation n'est pas magique ; sur un petit dataset, c'est le pré-entraînement de YOLO qui fait la différence


.. slide::

⚖️ Exercice 2 : Détection multi-objets (2 classes)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Dans cet exercice, vous allez créer un détecteur capable de distinguer deux objets différents sur la même image.

**Objectif :** Maîtriser la détection multi-classe et gérer plusieurs objets simultanés.

**Matériel nécessaire :**

- Deux objets distincts visuellement (ex: cube + cylindre)
- Smartphone ou webcam

**Partie A : Dataset multi-objets**

**Consigne :** Écrire un programme qui :

.. step::
    1) Capture ~200 images réparties ainsi par exemple :
    
    - **60 images** : objet 1 uniquement
    - **60 images** : objet 2 uniquement
    - **50 images** : les DEUX objets simultanément
    - **30 images** : aucun objet

.. step::
    2) Annote le dataset :
    
    - Classe 0 : objet_1 (ex: cube)
    - Classe 1 : objet_2 (ex: cylindre)
    - Format YOLO : ``class_id x_center y_center width height``

.. step::
    3) Organise et importe le dataset pour YOLO.


**Questions Partie A :**

.. step::
    4) Quelle est la difficulté principale de ce dataset comparé à l'exercice 1 ?

.. step::
    5) Comment équilibrer le dataset si un objet est plus difficile à détecter ?

.. step::
    6) Que se passe-t-il si les deux objets se chevauchent beaucoup ?


**Astuce Partie A :**

.. spoiler::
    .. discoverList::
        1. Les images avec les deux objets apprennent au modèle à les distinguer simultanément
        2. Difficulté : confusion entre classes si objets similaires, gestion multi-détections
        3. Équilibrage : augmenter les données de la classe sous-représentée
        4. Chevauchement : YOLO gère bien grâce au NMS (Non-Maximum Suppression)

**Résultat attendu Partie A :**

- Dataset de 200 images organisé en train/val/test
- Annotations multi-classe correctes (classe 0 et 1)
- Distribution équilibrée entre les 4 scénarios

.. slide::

**Partie B : YOLO multi-classe**

**Consigne :** Écrire un programme qui :

.. step::
    1) Crée le fichier ``dataset.yaml`` pour 2 classes :

    .. code-block:: yaml

       # data_yolo_multiclass/dataset.yaml
       path: /chemin/absolu/vers/data_yolo_multiclass
       train: train.txt
       val: val.txt
       test: test.txt
       names: ['label1', 'label2']

.. step::
    2) Entraîne YOLO11 multi-classe.

.. step::
    3) Évalue par classe (mAP, precision, recall, etc.).


**Questions Partie B :**

.. step::
    4) Comment YOLO gère-t-il plusieurs objets de classes différentes sur une même image ?

.. step::
    5) Que se passe-t-il si les deux objets se chevauchent fortement ?

.. step::
    6) Comment améliorer la détection si objet_1 est systématiquement mieux détecté qu'objet_2 ?

.. step::
    7) Pourquoi utiliser NMS (Non-Maximum Suppression) ?


**Astuce Partie B :**

.. spoiler::
    .. discoverList::
        1. YOLO prédit plusieurs boîtes par grille, chacune avec une classe
        2. NMS élimine les détections redondantes (IoU > seuil avec même classe)
        3. Si chevauchement fort : risque de supprimer une détection valide avec NMS agressif
        4. Améliorer détection déséquilibrée : augmenter weight de la classe faible, plus de données
        5. mAP@0.5 : moyenne precision avec IoU≥0.5 (localisation tolérante)
        6. mAP@0.5:0.95 : moyenne sur plusieurs seuils IoU (plus strict, meilleure métrique)
        7. NMS garde la boîte avec le plus haut score de confiance parmi les overlaps
        8. Analyser les confusions avec une matrice de confusion (classe prédite vs GT)

**Résultat attendu Partie B :**

- YOLO multi-classe entraîné
- Exemple obtenu sur notre dataset (125 images simples, fond uni) : mAP@0.5 ≈ 0.99 et mAP@0.5:0.95 ≈ 0.89 (≈ 0.90 pour le cube, ≈ 0.88 pour le cylindre). Les valeurs dépendent beaucoup de votre dataset. pour chaque objet


.. slide::

🏋️ Exercices supplémentaires 6
===============================
Dans cette section, il y a des exercices supplémentaires pour vous entraîner. Ils suivent le même classement de difficulté que précédemment.


.. slide::

⚖️ Exercice supplémentaire 1 : Visualisation des résultats de détection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cet exercice propose de visualiser et analyser les résultats de détection de vos modèles.

**Objectif :** Comprendre les forces et faiblesses de vos modèles de détection à travers la visualisation.

**Consignes** :

.. step::
    1) Charger les trois modèles entraînés dans l'exercice 1 : le CNN custom sans augmentation (``best_model_no_aug.pth``), le CNN custom avec augmentation (``best_model_with_aug.pth``) et YOLO11 (``weights/best.pt`` ou ``weights/last.pt`` dans le dossier ``runs/detect/`` de votre entraînement).

.. step::
    2) Écrire une fonction ``predire(model, dataset, i)`` qui renvoie la confiance et la boîte prédites pour l'image ``i``, avec la boîte au format ``[x1, y1, x2, y2]`` en pixels, pour les deux types de modèles :

    - CNN custom : sortie ``[has_object, x_center, y_center, width, height]`` ;
    - YOLO : ``result.boxes.conf`` et ``result.boxes.xyxy`` (section 7.7), en prédisant sur le fichier de l'image. S'il n'y a aucune boîte, la confiance vaut 0.

.. step::
    3) Créer une fonction qui affiche les meilleures détections, avec la vérité terrain (GT, *ground truth* : la boîte annotée) :

    .. code-block:: python

        def visualize_best_detections(model, dataset, num_examples=6):
            """
            Affiche les num_examples détections avec le meilleur IoU
            """
            # TODO: Pour chaque image avec objet : prédire avec predire et calculer l'IoU
            # TODO: Garder les détections de confiance > 0.5, triées par IoU décroissant
            # TODO: Afficher les num_examples premières en grille 2×3, sur la même image :
            #   - la boîte de la GT (vert)
            #   - la boîte prédite (rouge, en pointillés)
            #   - le titre : IoU = X.XX, confiance = X.XX
            pass

.. step::
    4) Créer une fonction qui affiche les images sans objet correctement identifiées (vrais négatifs) :

    .. code-block:: python

        def visualize_empty_images(model, dataset, num_examples=6):
            """
            Affiche les images sans objet correctement identifiées comme vides
            """
            # TODO: Garder les images sans objet dans la GT
            # TODO: Garder celles où la confiance prédite est ≤ 0.5
            # TODO: Afficher avec le titre : confiance = X.XX
            pass

.. step::
    5) Créer une fonction qui affiche les erreurs :

    .. code-block:: python

        def visualize_errors(model, dataset, num_examples=6):
            """
            Affiche les cas problématiques, une ligne par cas
            """
            # TODO: Cas 1 : faux positifs (détection sur une image sans objet)
            # TODO: Cas 2 : faux négatifs (objet non détecté)
            # TODO: Cas 3 : mauvaise localisation (objet détecté, mais IoU < 0.5)
            # TODO: Si un cas n'a aucun exemple, l'écrire dans sa ligne (pas de case vide)
            pass

.. step::
    6) Appliquer les trois fonctions aux trois modèles, sur le test set (``test_dataset``) puis sur le validation set (``val_dataset``) : avec une vingtaine d'images, un modèle peut ne faire aucune erreur sur l'un des deux.


**Questions :**

.. step::
    7) Quel type d'erreur est le plus fréquent pour chaque modèle ?

.. step::
    8) Dans quelles conditions les modèles ont-ils le plus de difficultés ?

.. step::
    9) YOLO fait-il des erreurs différentes du CNN custom ?


**Astuce :**

.. spoiler::
    .. discoverList::
        1. Pour dessiner les boîtes, reprenez ``patches.Rectangle`` (sections 5.3 et 6.5).
        2. Pour convertir la sortie du CNN en pixels, faites comme dans ``evaluate_all_dataset`` (section 6.4).
        3. Image sans objet : aucune boîte dans ``target['boxes']`` avec le Dataset du cours (section 5.1), ou ``target[0] == 0`` avec celui de l'astuce 2 de la partie B de l'exercice 1.
        4. Pour YOLO, retrouvez le fichier de l'image ``i`` avec ``dataset.indices[i]`` et ``dataset.dataset.image_files`` (sections 5.1 et 8.1).
        5. TP, FP, TN et FN : mêmes définitions que dans l'exercice 1 (astuce 6 de la partie B).
        6. Utilisez ``plt.subplots()`` pour les grilles, et ``ax.axis('off')`` pour les cases sans image.


**Résultat attendu :**

- 3 grilles par modèle : meilleures détections, images vides, erreurs
- Exemple sur notre dataset : YOLO ne fait aucune erreur, ni sur le test set ni sur le validation set ; le CNN se trompe surtout sur la localisation (IoU < 0.5), bien plus souvent avec augmentation
- Analyse comparative CNN vs YOLO : types d'erreurs et fréquence


.. slide::

⚖️ Exercice supplémentaire 2 : Effet de l'augmentation de données sur YOLO (2 classes)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Dans cet exercice, vous allez mesurer l'effet des augmentations appliquées par défaut par Ultralytics, sur le dataset à 2 classes de l'exercice 2.

**Objectif :** Évaluer l'apport de l'augmentation de données pour YOLO avec le mAP@0.5:0.95 de chaque classe.

**Consigne :** Écrire un programme qui :

.. step::
    1) Reprend le modèle YOLO11 de l'exercice 2 (partie B) : il a été entraîné avec les augmentations par défaut d'Ultralytics.

.. step::
    2) Entraîne un second YOLO11 sur le même ``dataset.yaml``, avec les mêmes paramètres, mais sans augmentation (paramètres de l'astuce 6 de la partie C de l'exercice 1). Ces paramètres règlent la mosaïque (``mosaic`` : 4 images assemblées en une), le miroir horizontal (``fliplr``), les variations de teinte, de saturation et de luminosité (``hsv_h``, ``hsv_s``, ``hsv_v``), la translation (``translate``) et le zoom (``scale``) :

    .. code-block:: python

       from ultralytics import YOLO

       model = YOLO('yolo11n.pt')
       results = model.train(
           data='data_yolo_multiclass/dataset.yaml',            # YAML de l'exercice 2
           # ADAPTEZ : les mêmes valeurs que dans l'exercice 2
           epochs=50, imgsz=224, batch=4, patience=20,
           project='runs/detect',
           name='yolo11_multiclass_no_aug',
           # augmentations désactivées
           mosaic=0, fliplr=0, hsv_h=0, hsv_s=0, hsv_v=0, translate=0, scale=0
       )

.. step::
    3) Évalue les deux modèles sur le test set (``split='test'``, section 8.4) et affiche un tableau comparatif. ``metrics.box.maps`` contient le mAP@0.5:0.95 de chaque classe, dans l'ordre de ``names`` :

    .. code-block:: python

       # TODO: Afficher le tableau comparatif
       # +-------------------------+-------------------+-------------------+
       # | Métrique (test set)     | Sans augmentation | Avec augmentation |
       # +-------------------------+-------------------+-------------------+
       # | mAP@0.5                 | 0.XXX             | 0.XXX             |
       # | mAP@0.5:0.95            | 0.XXX             | 0.XXX             |
       # | mAP@0.5:0.95 objet_1    | 0.XXX             | 0.XXX             |
       # | mAP@0.5:0.95 objet_2    | 0.XXX             | 0.XXX             |
       # +-------------------------+-------------------+-------------------+

.. step::
    4) Ré-entraîne le modèle sans augmentation avec une autre graine (paramètre ``seed`` de ``model.train``, 0 par défaut) et un autre ``name``, puis ajoute sa colonne au tableau.

.. step::
    5) Compare les courbes de loss train/val des entraînements avec et sans augmentation (``results.png``, section 7.5.4).


**Questions :**

.. step::
    6) Que mesure le mAP@0.5:0.95 ? Pourquoi est-il plus exigeant que le mAP@0.5 ?

.. step::
    7) Le mAP@0.5 permet-il de départager les deux modèles ? Et le mAP@0.5:0.95 ?

.. step::
    8) L'augmentation a-t-elle le même effet sur les deux classes ?

.. step::
    9) L'écart entre les modèles avec et sans augmentation est-il plus grand que l'écart entre les deux graines (étape 4) ? Que pouvez-vous en conclure ?

.. step::
    10) Le gap train/val (écart entre la loss d'entraînement et la loss de validation) change-t-il avec l'augmentation ?


**Astuce :**

.. spoiler::
    .. discoverList::
        1. mAP@0.5 et mAP@0.5:0.95 : relisez la note « Métriques de détection » de la section 7.6.
        2. ``metrics.box.map50`` et ``metrics.box.map`` donnent les mAP calculés sur toutes les classes (section 8.4).
        3. Pour vérifier les augmentations utilisées, ouvrez ``args.yaml`` dans le dossier de chaque entraînement (``runs/detect/<name>/``).
        4. Ouvrez aussi ``train_batch0.jpg`` dans les deux dossiers : il montre des images d'entraînement telles que le modèle les a vues.
        5. Dans ``results.png``, comparez ``train/box_loss`` et ``val/box_loss``. Attention : avec augmentation, la loss d'entraînement est calculée sur les images augmentées.


**Résultat attendu :**

- Trois dossiers d'entraînement dans ``runs/detect/`` : celui de l'exercice 2 (avec augmentation) et deux sans augmentation (deux graines), chacun avec ``weights/best.pt``, ``results.png`` et ``args.yaml``
- Dans le ``args.yaml`` des modèles sans augmentation : ``mosaic``, ``fliplr``, ``hsv_h``, ``hsv_s``, ``hsv_v``, ``translate`` et ``scale`` valent 0, et ``train_batch0.jpg`` ne montre aucune mosaïque
- Un tableau de 4 lignes (mAP@0.5, mAP@0.5:0.95, mAP@0.5:0.95 de chaque classe) et 3 colonnes, calculé sur les mêmes images de test pour tous les modèles
- Une conclusion argumentée : l'augmentation aide-t-elle YOLO sur ce dataset, et l'écart dépasse-t-il la variation d'un entraînement à l'autre ?


.. slide::

🌶️ Exercice supplémentaire 3 : Introduction au tracking basique (détection frame par frame)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cet exercice est une introduction au tracking d'objets en détectant frame par frame dans une vidéo.

**Objectif :**
Comprendre les bases de la détection vidéo et mesurer les performances en temps réel.

.. note::
    **Qu'est-ce que le tracking ?**

    Le tracking (suivi d'objets) consiste à détecter et identifier le **même objet** à travers les frames d'une vidéo. Dans cet exercice simplifié, vous allez uniquement **détecter** l'objet sur chaque frame indépendamment, **sans associer d'identité** entre les frames.

    Cette approche est utile pour :

    - Détecter la présence/absence d'un objet en temps réel
    - Mesurer la vitesse de votre système en FPS (*frames per second* : nombre de frames traitées par seconde)
    - Préparer le terrain pour un vrai tracking avec identités

**Matériel nécessaire :**

- Une vidéo MP4 d'environ 40 secondes, filmée dans les mêmes conditions que votre dataset (même objet, même fond, même éclairage)
- Un modèle YOLO entraîné (exercice 1 ou 2)

**Consignes** :

.. step::
    1) Filmer la vidéo de test, par exemple avec ce scénario :

    - 0-10 s : aucun objet visible
    - 10-20 s : l'objet entre dans le champ et se déplace
    - 20-30 s : l'objet sort du champ
    - 30-40 s : l'objet réapparaît

.. step::
    2) Implémenter la détection frame par frame sur vidéo :

    .. code-block:: python

       import cv2
       from ultralytics import YOLO
       import time

       def detect_on_video(model_path, video_path, output_path, conf_threshold=0.5):
           """Détecte les objets par frame, sauvegarde la vidéo et renvoie les stats."""
           # TODO: Charger le modèle YOLO
           # TODO: Ouvrir la vidéo (fps, dimensions, nb_frames)
           # TODO: Créer le VideoWriter pour la sortie
           # TODO: Boucle sur les frames :
           #   - Lire la frame
           #   - Cropper au centre et redimensionner comme à l'entraînement (section 2.5)
           #   - Mesurer le temps de la prédiction YOLO
           #   - Dessiner les détections + infos (numéro de frame, FPS)
           #   - Sauvegarder la frame
           # TODO: Libérer les ressources, afficher et renvoyer les stats
           #       (nombre de détections et temps de chaque frame)
           pass

.. step::
    3) Analyser les statistiques de détection :

    .. code-block:: python

       import matplotlib.pyplot as plt

       def plot_detection_stats(stats):
           """Visualise les stats renvoyées par detect_on_video."""
           # TODO: Graphique 1 : nombre de détections par frame (courbe)
           # TODO: Graphique 2 : distribution du nombre d'objets (histogramme)
           # TODO: Graphique 3 : temps de traitement par frame (courbe + moyenne)
           # TODO: Sauvegarder la figure
           pass


**Questions :**

.. step::
    4) Quel est le FPS moyen de votre système ? Est-ce suffisant pour traiter la vidéo en temps réel ?

.. step::
    5) Pourquoi le temps de traitement varie-t-il d'une frame à l'autre ?

.. step::
    6) Comment pourriez-vous améliorer la vitesse si elle est trop lente ?


**Astuce :**

.. spoiler::
    .. discoverList::
        1. Mesurez le temps avec ``time.time()`` juste avant et juste après ``model.predict(frame, conf=conf_threshold, verbose=False)`` (``verbose=False`` évite une ligne de log par frame).
        2. FPS moyen = nombre de frames / somme des temps de prédiction. Appelez-le ``fps_traitement`` : ``fps`` est déjà la cadence de la vidéo (section 2.3), dont le ``VideoWriter`` a besoin.
        3. Temps réel : comparez ``fps_traitement`` à la cadence de la vidéo.
        4. Tracez le temps par frame : la première frame est-elle différente des autres ? Le temps change-t-il quand l'objet apparaît ?
        5. Mesurez le FPS avec ``imgsz=224``, 320 et 640 (paramètre de ``model.predict``) : que constatez-vous ?
        6. Le crop au centre et le redimensionnement sont ceux de ``extraire_frames_crop_redimensionner`` (section 2.5) : sans eux, l'objet n'a pas la même taille qu'à l'entraînement.
        7. ``result.plot()`` renvoie la frame avec les boîtes, en BGR comme les frames d'OpenCV (section 7.7) : elle s'écrit directement dans la vidéo.
        8. Texte sur une image : ``cv2.putText(image, f"FPS : {fps_traitement:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)``.
        9. Vidéo de sortie : ``writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (largeur, hauteur))``, puis ``writer.write(image)`` pour chaque frame et ``writer.release()`` à la fin. ``(largeur, hauteur)`` doit être exactement la taille des images écrites, sinon la vidéo reste vide, sans message d'erreur.


**Résultat attendu :**

- Une vidéo de sortie avec les boîtes, le numéro de frame et le FPS
- Une figure de 3 graphiques : détections par frame, distribution du nombre d'objets, temps par frame
- Exemple sur CPU (yolo11n entraîné en 224×224, frames croppées en 224×224) : ≈ 11 ms par prédiction, soit ≈ 90 FPS


**Pour aller plus loin : Tracking avec identités**

.. note::
    **Limitations du tracking frame par frame :**

    Cette approche simple ne permet pas de :

    - Savoir si c'est le **même objet** d'une frame à l'autre
    - **Compter** combien d'objets distincts sont apparus dans la vidéo
    - Suivre les **trajectoires** et analyser les mouvements
    - Gérer les **occlusions** temporaires (objet caché puis réapparaît)

    **Solution : Tracking avec identités (Object ID)**

    Pour un vrai système de tracking, il faut :

    1. **Assigner un ID unique** à chaque objet détecté
    2. **Associer les détections** entre frames successives :
       - Comparer les positions (distance euclidienne)
       - Si deux détections sont proches → même objet
       - Si détection loin de tous les objets connus → nouvel objet
    3. **Gérer les disparitions** :
       - Garder l'ID en mémoire pendant N frames
       - Si l'objet réapparaît → retrouver son ID
       - Sinon → supprimer l'ID après N frames

    **Avec Ultralytics** : ``model.track`` attribue un identifiant à chaque objet suivi (voir la `documentation Ultralytics sur le tracking <https://docs.ultralytics.com/modes/track/>`_). Au premier appel, Ultralytics installe le paquet ``lap`` (connexion internet nécessaire).

    .. code-block:: python

        from ultralytics import YOLO
        # ADAPTEZ le chemin (section 8.3)
        model = YOLO('runs/detect/yolo11_my_object/weights/best.pt')
        # stream=True : une frame à la fois, sans tout garder en mémoire
        for result in model.track(source='video.mp4', stream=True):
            # identifiants des objets suivis (None si aucun)
            print(result.boxes.id)
