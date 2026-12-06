now that we have a wikipedia article database and a codec library, we can take some interesting features with the cross-product:

Allow the user to select articles and add them to a "shopping list" of articles they'd like to train a codec on. 

For browser load reasons, we will only support 1 custom codec, but this might change.

Once we have a prototype codec, we can scan for new articles that would benefit from this codec. This is run like a streaming search, with browsable results associated with the codec.

The codec can then be re-trained on the matching articles.

Also, we want this and other archive-specific codecs to appear in the pareto and histogram tabs.

