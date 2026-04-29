# PART 1: TEXT ANALYTICS
# 1. Data Preprocessing

# Load necessary libraries
library(dplyr)
library(tidytext)
library(tm)
library(SnowballC)
library(ggplot2)

# Load the dataset
reviews <- read.csv("C:/Users/Shaheena/Downloads/reviews_music.csv", stringsAsFactors = FALSE)

# Preprocessing: Remove stop words, punctuation, and apply stemming
reviews_clean <- reviews %>%
  mutate(text_clean = tolower(text)) %>%
  mutate(text_clean = removePunctuation(text_clean)) %>%
  mutate(text_clean = removeNumbers(text_clean)) %>%
  mutate(text_clean = removeWords(text_clean, stopwords("en"))) %>%
  mutate(text_clean = wordStem(text_clean))

# Tokenize the text for visualization
word_tokens <- reviews_clean %>%
  unnest_tokens(word, text_clean) %>%
  count(word, sort = TRUE) %>%
  filter(nchar(word) > 3) # Filter short words

# Visualize the most frequent words
ggplot(word_tokens[1:20, ], aes(x = reorder(word, n), y = n)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Top 20 Frequent Words in Reviews", x = "Words", y = "Frequency")

wordcloud(words = word_tokens$word, 
          freq = word_tokens$n, 
          min.freq = 5,  # Minimum frequency of words to include
          scale = c(3, 0.5),  # Control size of words
          colors = brewer.pal(8, "Dark2"),  # Color palette
          random.order = FALSE)  # Words will be placed by frequency

#-------------------------------------------------------------------------------

#2. Sentiment Analysis

# Load sentiment lexicon
library(sentimentr)

# Perform sentiment analysis on the review text
reviews_sentiment <- reviews_clean %>%
  mutate(sentiment_score = sentiment_by(text_clean)$ave_sentiment)

# Classify sentiment as positive, negative, or neutral
reviews_sentiment <- reviews_sentiment %>%
  mutate(sentiment_label = case_when(
    sentiment_score > 0.1 ~ "Positive",
    sentiment_score < -0.1 ~ "Negative",
    TRUE ~ "Neutral"
  ))

# Compare sentiment with ratings
sentiment_vs_rating <- reviews_sentiment %>%
  group_by(rating, sentiment_label) %>%
  summarize(count = n()) %>%
  ungroup()

ggplot(sentiment_vs_rating, aes(x = factor(rating), y = count, fill = sentiment_label)) +
  geom_bar(stat = "identity", position = "fill") +
  labs(title = "Sentiment Distribution by Rating", x = "Rating", y = "Proportion")

#-------------------------------------------------------------------------------

#3. Text Classification

# Text Classification 
library(e1071)
library(caret)

# Prepare data for classification
classification_data <- reviews_sentiment %>%
  select(text_clean, sentiment_label) %>%
  na.omit()

library(tm)
library(SnowballC)

# Create a corpus
corpus <- Corpus(VectorSource(classification_data$text_clean))

# Preprocess the corpus
corpus <- corpus %>%
  tm_map(content_transformer(tolower)) %>%
  tm_map(removePunctuation) %>%
  tm_map(removeNumbers) %>%
  tm_map(removeWords, stopwords("en")) %>%
  tm_map(stripWhitespace) %>%
  tm_map(stemDocument)

# Create a DocumentTermMatrix with sparsity control
dtm <- DocumentTermMatrix(corpus, control = list(bounds = list(global = c(5, Inf))))
dtm <- as.matrix(dtm)  # Convert to a smaller matrix

library(caret)

# Train-test split
set.seed(123)
train_idx <- sample(1:nrow(dtm), 0.7 * nrow(dtm))
train_data <- dtm[train_idx, ]
test_data <- dtm[-train_idx, ]
train_labels <- classification_data$sentiment_label[train_idx]
test_labels <- classification_data$sentiment_label[-train_idx]

# Select top 500 frequent terms
term_frequency <- colSums(as.matrix(dtm))
top_terms <- names(sort(term_frequency, decreasing = TRUE))[1:500]

dtm_reduced <- dtm[, top_terms]
dtm_reduced <- as.matrix(dtm_reduced)

# Update train and test sets
train_data <- dtm_reduced[train_idx, ]
test_data <- dtm_reduced[-train_idx, ]

library(randomForest)

# Train a Random Forest classifier
rf_model <- randomForest(x = train_data, y = as.factor(train_labels), ntree = 100)

# Make predictions
rf_predictions <- predict(rf_model, test_data)
confusionMatrix(rf_predictions, as.factor(test_labels))

#-------------------------------------------------------------------------------

#4. Topic Modelling

# Load necessary libraries
pacman::p_load(tm, topicmodels, tidytext, tidyverse, ldatuning)

# Preprocess the review text
reviews_clean <- reviews %>%
  mutate(text_clean = tolower(text)) %>%
  mutate(text_clean = removePunctuation(text_clean)) %>%
  mutate(text_clean = removeNumbers(text_clean)) %>%
  mutate(text_clean = removeWords(text_clean, stopwords("en"))) %>%
  mutate(text_clean = stripWhitespace(text_clean)) %>%
  mutate(text_clean = sapply(text_clean, function(x) stemDocument(x)))  # Apply stemming

# Create a corpus from the cleaned review text
corpus <- Corpus(VectorSource(reviews_clean$text_clean))

# Create a Document-Term Matrix (DTM)
dtm <- DocumentTermMatrix(corpus)
dtm <- removeSparseTerms(dtm, 0.99)  # Remove terms that are sparse in the corpus
dtm <- dtm[rowSums(as.matrix(dtm)) > 0, ]  # Remove rows with no terms

# Find the optimal number of topics based on coherence score
result <- FindTopicsNumber(dtm, topics = seq(2, 10, 1), metrics = "Griffiths2004")
FindTopicsNumber_plot(result)

# Find the number of topics with the maximum Griffiths2004 score
optimal_k <- result$topics[which.max(result$Griffiths2004)]
print(optimal_k)

# Choose the optimal number of topics
k <- 10  # Number of topics based on coherence score

# Fit the LDA model with the chosen number of topics
set.seed(123)
lda_model <- LDA(dtm, k = k, control = list(seed = 1234))

# View the top terms for each topic
terms(lda_model, 5)  # Display the top 5 terms in each topic

# Convert the LDA model to a tidy format for visualization
tidy_lda <- tidy(lda_model)

# Visualize the topic-term distributions
top_terms <- tidy_lda %>%
  group_by(topic) %>%
  slice_max(beta, n = 5) %>%
  ungroup() %>%
  arrange(topic, -beta)

# Plot the top terms for each topic
top_terms %>%
  mutate(term = reorder_within(term, beta, topic)) %>%
  ggplot(aes(term, beta, fill = factor(topic))) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~ topic, scales = "free") +
  coord_flip() +
  scale_x_reordered() +
  labs(title = "Top Terms in Each Topic", x = "Terms", y = "Beta (Importance)")

#-------------------------------------------------------------------------------

#Part 2: Integrating Analytics Techniques
#1. Customer Segmentation

# RFM Analysis
library(dplyr)
library(cluster)
library(factoextra)
library(ggplot2)

# Check the structure of the 'timestamp' column
str(reviews$timestamp)

# Convert the timestamp from milliseconds to seconds (divide by 1000)
reviews$timestamp <- reviews$timestamp / 1000

# Convert to POSIXct date-time format
reviews$timestamp <- as.POSIXct(reviews$timestamp, origin = "1970-01-01", tz = "UTC")

# Convert POSIXct to Date (if you only want the date without the time)
reviews$timestamp <- as.Date(reviews$timestamp)

# Verify the result
head(reviews$timestamp)

# RFM Analysis
rfm_data <- reviews %>%
  group_by(user_id) %>%
  summarize(
    # Calculate Recency (days since last purchase)
    recency = as.numeric(Sys.Date() - max(timestamp)),
    frequency = n(),  # Number of purchases (or reviews)
    monetary = sum(price, na.rm = TRUE)  # Sum of the 'price' column
  )

# Scale the RFM data (only the numeric values)
rfm_scaled <- scale(rfm_data[, c("recency", "frequency", "monetary")])

# Rename the scaled columns to avoid duplicate names
colnames(rfm_scaled) <- paste0(colnames(rfm_data[, c("recency", "frequency", "monetary")]), "_scaled")

# Combine the original RFM data with the scaled data
rfm_data_scaled <- cbind(rfm_data, rfm_scaled)

# Compute K-means for a range of k values to determine the optimal clusters
wcss <- sapply(1:10, function(k) {
  kmeans(rfm_scaled, centers = k, nstart = 25)$tot.withinss
})

# Plot the Elbow Method graph
ggplot(data.frame(K = 1:10, WCSS = wcss), aes(x = K, y = WCSS)) +
  geom_line() +
  geom_point() +
  labs(title = "Elbow Method for Optimal K", x = "Number of Clusters (K)", y = "WCSS")

# Apply K-means with the optimal number of clusters (assuming 3 clusters here)
set.seed(123)  # Set seed for reproducibility
kmeans_model <- kmeans(rfm_scaled, centers = 3, nstart = 25)

# Add the cluster labels to the RFM data (using original data)
rfm_data_scaled$segment <- kmeans_model$cluster

# Visualize the clusters (2D plot using recency and frequency)
ggplot(rfm_data_scaled, aes(x = recency, y = frequency, color = as.factor(segment))) +
  geom_point(size = 3) +
  labs(title = "Customer Segments based on Recency and Frequency", x = "Recency", y = "Frequency") +
  scale_color_discrete(name = "Segment")

# Summary of RFM metrics by cluster
segment_summary <- rfm_data_scaled %>%
  group_by(segment) %>%
  summarize(
    avg_recency = mean(recency),
    avg_frequency = mean(frequency),
    avg_monetary = mean(monetary),
    count = n()
  )

# Print the summary of RFM metrics by cluster
print(segment_summary)

#-------------------------------------------------------------------------------

#2. Regression Analysis

# Prepare data for regression
regression_data <- rfm_data_scaled %>%
  left_join(reviews_sentiment, by = "user_id") %>%
  na.omit()

View(regression_data)

# Linear regression model
clv_model <- lm(monetary ~ sentiment_score + recency + frequency, data = regression_data)

# Summary of the regression model
summary(clv_model)
#-------------------------------------------------------------------------------

#3. Recommender System

# Load your dataset (adjust the file path as needed)
data <- read.csv("C:/Users/Shaheena/Downloads/reviews_music.csv", stringsAsFactors = FALSE)

# Load necessary library for recommender system
library(recommenderlab)
library(dplyr)

# Subset relevant data
interaction_data <- data %>%
  select(user_id, asin, rating)

# Convert to a realRatingMatrix
interaction_matrix <- as(interaction_data, "realRatingMatrix")
head.matrix(interaction_matrix)

# Merge recency and frequency into the data
user_features <- data %>%
  select(user_id, recency) %>%
  distinct() %>%
  left_join(frequency, by = "user_id")

# Scale recency and frequency (e.g., min-max normalization)
user_features$recency_scaled <- scale(user_features$recency, center = TRUE, scale = TRUE)
user_features$frequency_scaled <- scale(user_features$frequency, center = TRUE, scale = TRUE)

# Merge with interaction data to adjust weights (example: apply weights based on recency)
weighted_data <- interaction_data %>%
  left_join(user_features, by = "user_id") %>%
  mutate(weighted_rating = rating * (1 / (1 + recency_scaled)))

# Convert weighted ratings into a matrix
weighted_matrix <- as(weighted_data, "realRatingMatrix")

# Define the evaluation scheme (80% training, 20% testing)
scheme <- evaluationScheme(
  weighted_matrix, 
  method = "split", 
  train = 0.8, 
  given = 3, 
  goodRating = 4
)

# Extract training and testing sets
train <- getData(scheme, "train")
test <- getData(scheme, "known")  # Known part of the test data
unknown <- getData(scheme, "unknown")

# Train a recommender model (User-Based Collaborative Filtering)
recommender <- Recommender(train, method = "UBCF")

# Predict top 5 recommendations for test users
predictions <- predict(recommender, test, n = 3)

# Convert predictions to a list
recommendation_list <- as(predictions, "list")

# Print recommendations for each user
for (user in names(recommendation_list)) {
  cat("User:", user, "\n")
  cat("Top 3 Recommendations:", paste(recommendation_list[[user]], collapse = ", "), "\n\n")
}

# Define an evaluation scheme
evaluation <- evaluationScheme(
  weighted_matrix, 
  method = "split", 
  train = 0.8, 
  given = 3, 
  goodRating = 4
)

# Evaluate using collaborative filtering
results <- evaluate(
  evaluation, 
  method = "UBCF", 
  type = "topNList", 
  n = c(1, 3, 5)
)

# View evaluation results
avg(results)
