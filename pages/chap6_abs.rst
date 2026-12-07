.. slide::
Résumé des concepts clés du chapitre 6
================

.. slide::

📖 1. Classification vs détection
-----------------

- **Classification** (chapitre 5) : une classe pour toute l'image
- **Détection** : pour chaque objet, sa **classe**, sa **boîte englobante** et un **score de confiance** (entre 0 et 1)

**Formats d'une boîte englobante** :

- ``(x1, y1, x2, y2)`` : coins supérieur gauche et inférieur droit, en pixels (PyTorch)
- ``(x, y, w, h)`` : coin supérieur gauche et taille, en % de l'image (Label Studio)
- ``(x_center, y_center, w, h)`` normalisé (YOLO) : centre et taille de la boîte divisés par la taille de l'image, donc entre 0 et 1

.. slide::

📖 2. Préparer les données
-------------------

- **Pipeline** : vidéo → images (*frames*) → annotation → export → Dataset
- **Sous-échantillonnage** : on garde une frame sur ``intervalle`` (vidéo à 30 fps, 1 image par seconde → ``intervalle=30``) ; 50 à 200 images suffisent pour débuter
- **Crop au centre** puis redimensionnement en $$224×224$$ dès l'extraction : pas de déformation, contrairement au redimensionnement direct d'une vidéo non carrée

**Label Studio** :

- Projet « Object Detection with Bounding Boxes », un label par classe, des boîtes qui englobent tout l'objet et des annotations cohérentes d'une image à l'autre
- À plusieurs : tout le monde se connecte au Label Studio d'**une seule** personne (son adresse IP), puis chacun clique sur « Label All Tasks »
- Export **« YOLO with Images »** : ``images/``, ``labels/`` (un ``.txt`` par image), ``classes.txt`` et ``notes.json``
- Une ligne par objet dans le ``.txt`` : ``class_id x_center y_center width height`` ; l'ordre des classes dans ``classes.txt`` donne les ``class_id`` (0, 1, 2…)

.. slide::

📖 3. Dataset et CNN de régression de boîte
-------------------

**Dataset** (``YOLODetectionDataset``) :

- Lit une image et son ``.txt``, puis convertit chaque boîte YOLO normalisée en ``[x1, y1, x2, y2]`` en pixels
- Renvoie l'image et un dictionnaire ``target`` (``boxes``, ``labels``, ``image_id``)
- Découpage train/val/test (70 / 15 / 15 %) avec ``random_split`` et la graine 42, comme au chapitre 5
- ``collate_fn`` du ``DataLoader`` : nécessaire, car le nombre de boîtes peut changer d'une image à l'autre

**CNN de régression** (``SimpleBBoxRegressor``, **un seul objet** par image) :

- Bloc ``convolutions`` (*backbone*) qui extrait les caractéristiques, puis bloc ``regression`` (*head*) qui prédit 4 valeurs ``(x_center, y_center, w, h)`` entre 0 et 1 (``nn.Sigmoid``)
- Loss ``nn.MSELoss()``, optimiseur Adam, même boucle train/val qu'au chapitre 5
- **IoU** (*Intersection over Union*) = aire de l'intersection / aire de l'union des deux boîtes : 0 si elles sont disjointes, 1 si elles sont identiques. Une prédiction est correcte si IoU ≥ 0.5

.. slide::

📖 4. YOLO
-------------------

- **Principe** : 3 grilles ($$80×80$$, $$40×40$$ et $$20×20$$ pour une image $$640×640$$) donnent $$8400$$ boîtes candidates, chacune avec 4 valeurs de boîte et un score par classe
- **Filtrage** : on enlève les boîtes de score trop faible (``conf``), puis le **NMS** supprime les boîtes de la même classe qui se chevauchent trop (IoU > seuil) avec une boîte de meilleur score
- **Modèle** : ``yolo11n.pt`` (Nano), pré-entraîné sur COCO (80 classes) ; COCO128 (128 images) pour un premier entraînement rapide

**Métriques** (une détection est correcte si IoU ≥ 0.5 avec un vrai objet de la même classe) :

- **Precision** = détections correctes / boîtes prédites : peu de fausses alarmes si elle est haute
- **Recall** = détections correctes / objets réellement présents : peu d'objets oubliés s'il est haut
- **mAP@0.5** : précision moyenne avec un seuil IoU de 0.5 ; **mAP@0.5:0.95** : précision moyenne sur plusieurs seuils IoU, plus stricte

.. slide::

📖 5. Même étape, méthodes différentes : CNN (PyTorch) et YOLO (Ultralytics)
-------------------

+--------------+---------------------------------------------+-------------------------------+
| Étape        | CNN (PyTorch)                               | YOLO (Ultralytics)            |
+==============+=============================================+===============================+
| Entraînement | ``model.train()`` + boucle à écrire         | ``model.train(data=...)``     |
+--------------+---------------------------------------------+-------------------------------+
| Validation   | ``model.eval()`` + ``torch.no_grad()``      | automatique à chaque epoch    |
+--------------+---------------------------------------------+-------------------------------+
| Test         | ``model.eval()`` + ``evaluate_all_dataset`` | ``model.val(split='test')``   |
+--------------+---------------------------------------------+-------------------------------+
| Prédiction   | ``model.eval()`` + ``model(images)``        | ``model.predict(source=...)`` |
+--------------+---------------------------------------------+-------------------------------+

💡 Pendant l'entraînement, YOLO garde la meilleure epoch dans ``best.pt``, et ``patience`` arrête l'entraînement s'il ne progresse plus.

⚠️ Avec un CNN, ``model.train()`` et ``model.eval()`` changent seulement de **mode**. Avec YOLO, ``model.eval()`` ne calcule aucune métrique : c'est ``model.val()``.

.. slide::

📖 6. YOLO sur son propre dataset
-------------------

- **Mêmes images** que le CNN : ``train.txt``, ``val.txt`` et ``test.txt`` listent les images de chaque partie du ``random_split`` ; YOLO retrouve seul le label de chaque image (``images/`` → ``labels/``)
- **Fichier** ``dataset.yaml`` : ``path``, ``train``, ``val``, ``test`` et ``names`` (noms des classes)
- **Comparaison** : la même fonction ``evaluate_all_dataset`` sur les mêmes images de test, grâce à ``YOLOCommeCNN``
- **SimpleBBoxRegressor** pour un seul objet, dans un dataset simple et contrôlé ; **YOLO** pour plusieurs objets, plusieurs classes et des images réelles
