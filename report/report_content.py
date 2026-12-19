"""Report text for module_summary (shared by the Word and PDF renderers).

Every number below comes from deep_learning.ipynb (see results/*.csv)."""

C = lambda name: f"<font face='Courier'>{name}</font>"

# ---------- Report Overview ----------
P("Report Overview", "h1")
P("This project trains a deep learning model to recognise land use in satellite images: given a small Sentinel-2 image "
  "patch, the model decides whether it shows, for example, a forest, a highway, a river or a residential area. The data "
  "is the RGB version of the <i>EuroSAT</i> dataset (Helber et al., 2019), 27,000 labelled images in 10 classes. The "
  "model is a <b>convolutional neural network (CNN)</b> built in PyTorch, and the controlled experiment tests one "
  "question: does adding dropout to the network's classifier reduce overfitting and improve accuracy?")

# ---------- Dataset and Task Description ----------
P("Dataset and Task Description", "h1")
P("EuroSAT was built by Helber et al. (2019) from images of the European Union's Sentinel-2 satellites, taken over 34 "
  "European countries. Each image is a 64 × 64 pixel patch at 10 m per pixel, so one patch covers about 640 × 640 m "
  "on the ground, and it carries exactly one of ten labels: <i>AnnualCrop</i>, <i>Forest</i>, "
  "<i>HerbaceousVegetation</i>, <i>Highway</i>, <i>Industrial</i>, <i>Pasture</i>, <i>PermanentCrop</i>, "
  "<i>Residential</i>, <i>River</i> and <i>SeaLake</i>. The RGB version used here has 27,000 images, with between "
  "2,000 (<i>Pasture</i>) and 3,000 images per class, so the classes are nearly balanced. The data is real satellite "
  "imagery released under the MIT licence; the notebook downloads it automatically through " +
  C("torchvision.datasets.EuroSAT") + ", and the README explains how to set it up by hand.")
P("This is a <b>supervised, single-label, multi-class image classification</b> task. The notebook checked the data "
  "before training. All images are 64 × 64 × 3, none are exact duplicates, and three are almost uniform in colour "
  "(they were kept because open water can look like that). The colour statistics showed that some classes, such as "
  "<i>Forest</i> and <i>SeaLake</i>, are already separable by brightness, while the agricultural and vegetation "
  "classes differ mainly in texture and field patterns (Figure 1). Learning those spatial patterns is the reason to use "
  "a CNN rather than a model on summary statistics. The images were split once, stratified by class, into 18,900 "
  "training, 4,050 validation and 4,050 test images. Pixel values were scaled to [0, 1] and standardised per colour "
  "channel with the mean and standard deviation of the training set only, so the validation and test images did not "
  "influence preprocessing.")
figure("fig2_samples.png", 1, "Two Random EuroSAT Images per Class", 6.5)

# ---------- Model Architecture and Design Decisions ----------
P("Model Architecture and Design Decisions", "h1")
P("The baseline has three convolutional blocks and a small fully connected classifier. Each block applies a 3 × 3 "
  "convolution, batch normalisation, a ReLU activation and 2 × 2 max pooling. The blocks have 16, 32 and 64 filters, "
  "so the image shrinks from 64 × 64 to 8 × 8 pixels while the number of feature maps grows. The classifier flattens "
  "the 64 × 8 × 8 feature maps into 4,096 values and passes them through a hidden layer of 256 ReLU units to 10 "
  "output scores, one per class. The model has 1,075,098 trainable parameters, about 98% of them in the 4,096 → 256 "
  "layer.")
P("<b>Why a CNN.</b> Convolutional layers connect each unit only to a small neighbourhood of the image and reuse the "
  "same filter weights at every position, and pooling makes the features tolerant to small shifts; stacking such layers "
  "builds a hierarchy from edges and colours to larger patterns (LeCun et al., 2015). This fits land-use images well: a "
  "field pattern, a roof grid or a road means the same thing wherever it appears in the patch. Recurrent networks and "
  "Transformers are designed for sequences and offer no advantage on small, fixed-size images like these. The network "
  "was kept small on purpose so that each run took about two minutes on a laptop GPU and both configurations could "
  "be trained three times.")
P("<b>Layers and training choices.</b> Batch normalisation standardises the inputs of each layer within a "
  "mini-batch, which allows higher learning rates and makes training less sensitive to the initial weights (Ioffe "
  "&amp; Szegedy, 2015). The network was trained with the Adam optimiser, which adapts the step size for each "
  "parameter and works well with its default settings on many problems (Kingma &amp; Ba, 2015), here with a learning "
  "rate of 0.001, mini-batches of 128 and 15 epochs. The loss is cross-entropy over the 10 softmax "
  "outputs, the standard choice for single-label classification. After every epoch the model was scored on the "
  "validation set and the weights from the epoch with the highest validation accuracy were kept for testing. This is "
  "a simple form of early stopping, which limits overfitting by not using the weights from late epochs where the "
  "model has started to memorise its training data (Goodfellow et al., 2016). No data augmentation was used, so that "
  "dropout would be the only regulariser that differed between the two models.")

# ---------- Experimental Comparison ----------
P("Experimental Comparison", "h1")
P("The experiment changed exactly one setting: the dropout probability in the classifier, from <i>p</i> = 0.0 "
  "(baseline) to <i>p</i> = 0.5. Dropout randomly switches off units during training, so the network cannot rely on "
  "specific combinations of units; Srivastava et al. (2014) showed that this reduces overfitting and that it works like "
  "averaging many smaller networks, and they found <i>p</i> = 0.5 to be a good default for hidden units. In both "
  "models the dropout layers sit before the 4,096 → 256 layer and before the output layer. In the baseline they are "
  "present but do nothing, so the two models have identical layers and parameter counts.")
P("This is a meaningful comparison because the baseline showed the problem dropout is meant to fix. By epoch 15 its "
  "training accuracy was 97–98%, while validation accuracy stayed at 88.5–90.6% and validation loss stopped improving "
  "after epoch 9–12. Since almost all parameters sit in the fully connected layer, that is where dropout was applied. "
  "Everything else was held constant: data split, preprocessing, architecture, loss, optimiser, learning rate, batch "
  "size, number of epochs, the rule for choosing the best epoch, and hardware. Each configuration was trained with the "
  "same three seeds (0, 1, 2). A seed changes the starting weights, the batch order and the dropout masks, but not the "
  "data split, so the same-seed pairs give an estimate of how much of any difference is just random variation.")

# ---------- Results and Interpretation ----------
P("Results and Interpretation", "h1")
P("Table 1 summarises the test results. The two configurations are practically equal in accuracy: 90.50% for the "
  "baseline and 90.75% with dropout. The per-seed differences were +0.07, −0.32 and +0.99 percentage points, so the "
  "mean gain of 0.25 points is smaller than the variation between seeds (standard deviations of 0.66 and 1.11 points). "
  "Three seeds are not enough to show that dropout improves accuracy here, and the honest conclusion is that it did "
  "not change accuracy in any reliable way. Macro F1, which weights every class equally, tells the same story.")
table(1, "Test-Set Results for Both Configurations (Mean of Three Seeds)", [
    ["Metric", "Baseline (p = 0.0)", "Dropout (p = 0.5)"],
    ["Test accuracy (SD)", "90.50% (0.66)", "90.75% (1.11)"],
    ["Macro F1 (SD)", "0.902 (0.006)", "0.905 (0.011)"],
    ["Training accuracy, epoch 15", "97.6%", "92.7%"],
    ["Validation minus training loss, epoch 15", "0.30", "0.12"],
    ["Expected calibration error", "0.035", "0.021"],
    ["Mean confidence on wrong predictions", "0.76", "0.69"],
    ["Epoch with best validation accuracy", "12.3", "14.0"],
], "Test set of 4,050 images. Expected calibration error uses 15 confidence bins. Produced in deep_learning.ipynb.",
    [3.1, 1.6, 1.6])
P("Dropout did, however, change <i>how</i> the network learned (Figure 2). The baseline is a clear example of "
  "overfitting. Its mean training loss fell from 0.56 to 0.07, but its validation loss was lowest (0.31–0.35) at "
  "epochs 9–12 and was higher again at epoch 15, and the gap between validation and training loss grew almost in a "
  "straight line to 0.30. With dropout the gap was 0.12 at epoch 15, about 60% smaller, and training accuracy stayed at "
  "92.7%. The price is slower learning: for the first eight epochs the dropout model's mean validation accuracy was "
  "1.7–4.0 points lower, and its validation loss was still falling at epoch 15. Under a fixed budget of 15 epochs, dropout "
  "traded overfitting for slower learning rather than for extra accuracy. With more epochs the regularised model might "
  "pull ahead, but this experiment did not test that.")
figure("fig3_learning_curves.png", 2, "Loss, Validation Accuracy and Generalisation Gap per Epoch", 6.5,
       "Lines show the mean of three seeds and shaded bands the range between seeds. Produced in deep_learning.ipynb.")
P("A second observation is how unstable training was in both models. Validation accuracy sometimes fell sharply for a "
  "single epoch, for example from 0.863 to 0.829 at epoch 12 for the baseline with seed 0, and from 0.872 to 0.811 at "
  "epoch 14 for the dropout model with seed 0. Training loss jumped in the same epochs (baseline, seed 0: from 0.156 to "
  "0.297), so these spikes are most likely optimisation noise (a constant learning rate and noisy mini-batches), not overfitting. Because of them, "
  "the final epoch is not a reliable model, and choosing the best validation epoch mattered for both configurations.")
P("The clearest practical difference is in confidence. A model is well calibrated when its predicted probability "
  "matches how often it is right, and modern deep networks tend to be over-confident (Guo et al., 2017). The expected "
  "calibration error fell from 0.035 to 0.021 with dropout, and the average confidence on wrong answers fell from 0.76 "
  "to 0.69. For a non-technical reader: both models get about 9 out of 10 images right, but when the dropout model is "
  "wrong it is less sure of itself, so its confidence is a more useful signal for deciding which images a person "
  "should check.")
P("<b>Error cases.</b> Errors are concentrated in a few class pairs. The five most frequent confusions across the six "
  "models, such as <i>PermanentCrop</i> predicted as <i>HerbaceousVegetation</i> and <i>River</i> predicted as "
  "<i>Highway</i>, account for about 31% of all errors. They involve either vegetation classes that differ only in fine "
  "texture or thin linear structures crossing fields. Equal accuracy also hid different behaviour (Figure 3). Both "
  "seed-0 models scored 89.8%, but the baseline labelled 38 <i>Industrial</i> images as <i>Residential</i>, against 2 "
  "for the dropout model, while the dropout model labelled 46 <i>Highway</i> images as <i>PermanentCrop</i>, against "
  "24 for the baseline. Only 242 test images were wrong for both models.")
figure("fig5_confusion_matrices.png", 3, "Test-Set Confusion Matrices of the Seed-0 Models", 6.5,
       "Rows are true classes and columns predicted classes; cells are image counts. Produced in deep_learning.ipynb.")
P("Figure 4 shows the dropout model's most confident mistakes, all made with at least 99% confidence. Several of "
  "these images contain more than one land use: a motorway passing industrial buildings is labelled <i>Highway</i> "
  "but predicted <i>Industrial</i>, and a narrow river between farm fields (" + C("River_228.jpg") + ") is labelled "
  "<i>River</i> but predicted <i>AnnualCrop</i>. Since EuroSAT gives each patch a single label, some of these "
  "\"errors\" are reasonable answers to an ambiguous image. Dropout lowered the average confidence on errors, but it did "
  "not remove these near-certain mistakes.")
figure("fig6_confident_errors.png", 4, "The Twelve Most Confident Mistakes of the Dropout Model (Seed 0)", 6.5)

# ---------- Limitations and Risks ----------
P("Limitations and Risks", "h1")
P("<b>Evaluation.</b> All runs share one train/validation/test split, and each configuration was trained only three "
  "times. With differences of a fraction of a percentage point and seed spreads of up to 1.1 points, the accuracy "
  "comparison is inconclusive rather than negative. The fixed budget of 15 epochs also favours the faster-learning "
  "baseline, since the dropout model had not converged. Two complete runs of the notebook on the same machine gave identical "
  "metrics, but on other hardware (CPU or an NVIDIA GPU) the numbers will differ slightly.")
P("<b>Dataset.</b> EuroSAT covers only European landscapes, so the reported accuracy says nothing about farms, cities "
  "or rivers elsewhere in the world. Each patch has one label even when it contains several land uses, which both "
  "creates label noise and penalises sensible predictions, as the confident errors in Figure 4 show. Only the three "
  "visible colour bands were used, while Sentinel-2 records 13 spectral bands, and Helber et al. (2019) report "
  "clearly higher accuracy with deeper networks pretrained on large image collections.")
P("<b>Architecture and training.</b> The CNN is deliberately small and was trained from scratch without data "
  "augmentation or a learning-rate schedule. The single-epoch loss spikes show that the optimisation itself was noisy, "
  "and some of the remaining 9–10% error may come from this rather than from the limits of the data.")

# ---------- Ethical and Responsible Use ----------
P("Ethical and Responsible Use", "h1")
P("Satellite-based land-use classification is used more and more to measure agriculture, settlement and "
  "environmental change where field surveys are expensive, and such models depend on labelled ground data, which is "
  "much scarcer in some regions than in others (Burke et al., 2021). The main risk of this model is "
  "<b>geographic bias through misuse outside its domain</b>. It has only seen European landscapes, so applied to, for "
  "example, smallholder farms or informal settlements in another region, it could misclassify them systematically "
  "while still reporting high confidence. If such outputs fed into decisions about land rights, aid or environmental "
  "enforcement, the errors would fall on communities that were never represented in the training data.")
P("A second, concrete risk comes from the error pattern measured here. The most common confusions are between "
  "agricultural classes (<i>PermanentCrop</i>, <i>AnnualCrop</i>, <i>HerbaceousVegetation</i>), and the models make "
  "some of their mistakes with near-100% confidence. If a model like this were used to check farmers' declared land use, "
  "for example for subsidy payments, a confident wrong label could trigger a penalty for a farmer who did nothing "
  "wrong. Any such use would need human review of flagged cases, calibrated confidence scores, and clear "
  "documentation of where the training data comes from and what it covers, as proposed with datasheets for datasets "
  "(Gebru et al., 2021). At 10 m per pixel the images cannot identify individual people, so direct personal "
  "surveillance is not a realistic risk of this particular model.")

# ---------- Future Improvements ----------
P("Future Improvements", "h1")
P("Several next steps follow directly from the results. (1) <b>Longer training with a learning-rate schedule</b>: "
  "train both configurations until validation loss stops improving and lower the learning rate over time, which should "
  "reduce the loss spikes and show whether dropout gains accuracy once it has converged. (2) <b>Data augmentation</b>: "
  "overhead images have no natural \"up\", so flips and 90° rotations are label-preserving and would add training "
  "variety at no labelling cost; it would be tested as its own controlled experiment. (3) <b>More spectral "
  "information and transfer learning</b>: use all 13 Sentinel-2 bands, which separate vegetation types better than RGB, "
  "or fine-tune a network pretrained on a large image collection, as Helber et al. (2019) did. (4) <b>More reliable "
  "evaluation</b>: five or more seeds, or cross-validation, so that differences of half a percentage point can be "
  "judged. (5) <b>Calibration</b>: apply temperature scaling after training, a simple fix that Guo et al. (2017) "
  "found effective, and report calibration alongside accuracy. (6) <b>Wider and richer labels</b>: test on images from "
  "outside Europe before any use there, and allow several labels per patch for mixed scenes.")

# ---------- References ----------
page_break()
P("References", "h1")
for r in [
    "Burke, M., Driscoll, A., Lobell, D. B., &amp; Ermon, S. (2021). Using satellite imagery to understand and promote "
    "sustainable development. <i>Science, 371</i>(6535), Article eabe8628. https://doi.org/10.1126/science.abe8628",
    "Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé, H., III, &amp; Crawford, K. (2021). "
    "Datasheets for datasets. <i>Communications of the ACM, 64</i>(12), 86–92. https://doi.org/10.1145/3458723",
    "Goodfellow, I., Bengio, Y., &amp; Courville, A. (2016). <i>Deep learning</i>. MIT Press. "
    "https://www.deeplearningbook.org",
    "Guo, C., Pleiss, G., Sun, Y., &amp; Weinberger, K. Q. (2017). On calibration of modern neural networks. In "
    "<i>Proceedings of the 34th International Conference on Machine Learning</i> (Vol. 70, pp. 1321–1330). PMLR. "
    "https://proceedings.mlr.press/v70/guo17a.html",
    "Helber, P., Bischke, B., Dengel, A., &amp; Borth, D. (2019). EuroSAT: A novel dataset and deep learning benchmark "
    "for land use and land cover classification. <i>IEEE Journal of Selected Topics in Applied Earth Observations and "
    "Remote Sensing, 12</i>(7), 2217–2226. https://doi.org/10.1109/JSTARS.2019.2918242",
    "Ioffe, S., &amp; Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal "
    "covariate shift. In <i>Proceedings of the 32nd International Conference on Machine Learning</i> (Vol. 37, "
    "pp. 448–456). PMLR. https://proceedings.mlr.press/v37/ioffe15.html",
    "Kingma, D. P., &amp; Ba, J. (2015). Adam: A method for stochastic optimization. In <i>3rd International "
    "Conference on Learning Representations</i>. https://arxiv.org/abs/1412.6980",
    "LeCun, Y., Bengio, Y., &amp; Hinton, G. (2015). Deep learning. <i>Nature, 521</i>(7553), 436–444. "
    "https://doi.org/10.1038/nature14539",
    "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., &amp; Salakhutdinov, R. (2014). Dropout: A simple way "
    "to prevent neural networks from overfitting. <i>Journal of Machine Learning Research, 15</i>(56), 1929–1958. "
    "https://jmlr.org/papers/v15/srivastava14a.html",
]:
    P(r, "ref")
