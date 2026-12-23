manifest {
    apiVersion = 2,
    name = "General Store Buyer",
    version = "1.0",
    author = "MarketDesk",
    description = "Buy items from a named shopkeeper and classify every refusal reason.",
    category = "Economy",
    tags = { "shop", "buying", "refusal" },
    settings = {
        keeper = { type = "string", default = "Shop keeper", label = "Shopkeeper name" },
        item = { type = "string", default = "Pot", label = "Item to buy" },
        quantity = { type = "number", default = 5, min = 1, max = 28, label = "Delta quantity" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local keeper = api.settings.str("keeper", "Shop keeper")
        local item = api.settings.str("item", "Pot")
        local qty = api.settings.num("quantity", 5)
        local receipt = api.shop.buy({
            keeper = keeper,
            item = item,
            quantity = qty,
        })
        api.log("Shop receipt: bought=", receipt.bought, "held=", receipt.held, "refusal=", receipt.refusal)
        if receipt.refusal == "coins" then
            api.stop("Out of coins while buying " .. item)
        elseif receipt.refusal == "stock" then
            api.stop("Keeper out of stock for " .. item)
        elseif receipt.refusal == "space" then
            api.stop("Backpack full while buying " .. item)
        elseif receipt.refusal ~= nil then
            api.stop("Shop refused: " .. receipt.refusal)
        end
        api.stop(string.format("Bought %d %s (now holding %d)", receipt.bought, item, receipt.held))
    end,
}
