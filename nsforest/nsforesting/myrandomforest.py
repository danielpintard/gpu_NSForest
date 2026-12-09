import pandas as pd
import scanpy as sc
from sklearn.ensemble import RandomForestClassifier as cpu_RFC

def myRandomForest(adata, df_dummies, cl, n_trees, n_top_genes, binary_dummies, n_jobs = None, use_gpu = False):
    """\
    Running sklearn.ensemble's RandomForestClassifier on the binary dummy variables. 

    Parameters
    ----------
        adata: AnnData
            Annotated data matrix.
        df_dummies: pd.DataFrame
            Dummy dataframe for one vs all model. 
        cl: str
            Specified `cluster_header` value. 
        n_trees: int (default: 1000)
            `n_estimators` parameter in sklearn.ensemble's RandomForestClassifier. 
        n_jobs: int (default: -1)
            `n_jobs` parameter in sklearn.ensemble's RandomForestClassifier. 
        beta: float (default: 0.5)
            `beta` parameter in sklearn.metrics's fbeta_score. 
        n_top_genes: int (default: 15)
            Taking the top `n_top_genes` genes ranked by sklearn.ensemble's RandomForestClassifier as input for sklearn.tree's DecisionTreeClassifier. 
        binary_dummies: pd.DataFrame
            Dataframe of binary scores filtered by `gene_selection`. 

    Returns
    -------
    top_rf_genes: list 
        The top `n_top_genes` genes ranked by Gini Impurity. 
    """
    x_train = adata.to_df()
    y_train = df_dummies[cl]
    
    ## pre-select genes based on gene_selection criterium
    ind_genes_selected = binary_dummies.loc[cl] == 1
    x_train = x_train.loc[:,ind_genes_selected]   # subset x_train
    print(f"\tPre-selected {x_train.shape[1]} genes to feed into Random Forest.")

    if x_train.shape[1] == 0: return pd.Series()

    if use_gpu:
        try:
            import cupy as cp
            from cuml.ensemble import RandomForestClassifier as gpu_RFC
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "cupy and cuml are required for GPU acceleration. Install these packages and their dependencies"
                )from e
        
        # push data to the GPU
        x_gpu = cp.array(x_train.values, dtype=cp.float32)
        y_gpu = cp.array(y_train.values, dtype=cp.int32)
        # using cuML API - notice it's interface is nearly identical to scikit-learn's API, minus n_bins param
        rf_clf = gpu_RFC(n_estimators=n_trees, n_bins = 128, random_state=123456)
        rf_clf.fit(x_gpu, y_gpu)
        top_rf_genes = pd.Series(rf_clf.feature_importances_, index=x_train.columns).sort_values(ascending=False)[:n_top_genes]
    else: 
        rf_clf = cpu_RFC(n_estimators=n_trees, n_jobs=n_jobs, random_state=123456) #<===== criterion="gini", by default
        rf_clf.fit(x_train, y_train)
        ## get feature importance and rank/subset top genes
        top_rf_genes = pd.Series(rf_clf.feature_importances_, index=x_train.columns).sort_values(ascending=False)[:n_top_genes]
        
    return top_rf_genes