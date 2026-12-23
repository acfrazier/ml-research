manifest {
    apiVersion = 2,
    name = "Shop to Bank Shuttle",
    version = "1.0",
    author = "TradeRoute",
    description = "Buy shop stock in batches and automatically bank purchases or refill coins.",
    category = "Economy",
    tags = { "shop", "banking", "shuttle" },
    settings = {
        keeper = { type = "string", default = "Shop keeper", label = "Shopkeeper" },
        item = { type = "string", default = "Bucket", label = "Item to buy" },
        batch = { type = "number", default = 5, min = 1, max = 27, label = "Batch size" },
        trips = { type = "number", default = 1, min = 1, max = 20, label = "Max shuttle trips" },
    },
    capabilities = {},
}

local tripsDone = 0
local totalBought = 0

local function bankCycle(api: Api, pullCoins: boolean): boolean
    local opened = api.bank.openNearest()
    if opened.status ~= "done" then
        return false
    end
    api.bank.depositAll()
    if pullCoins and (api.bank.count("Coins") or 0) > 0 then
        api.bank.withdraw("Coins", "Withdraw-All")
        api.wait()
    end
    local closed = api.bank.close()
    return closed.status == "done"
end

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        if tripsDone >= api.settings.num("trips", 1) then
            api.stop(string.format("Shuttle done: %d bought in %d trips", totalBought, tripsDone))
        end
        local item = api.settings.str("item", "Bucket")
        local res = api.shop.buy({
            keeper = api.settings.str("keeper", "Shop keeper"),
            item = item,
            quantity = api.settings.num("batch", 5),
        })
        totalBought += res.bought
        if res.refusal == "space" then
            if not bankCycle(api, false) then
                api.stop("Bank deposit cycle failed")
            end
        elseif res.refusal == "coins" then
            if not bankCycle(api, true) then
                api.stop("Could not refill coins from bank")
            end
        elseif res.refusal == "stock" then
            api.stop("Shop out of stock for " .. item)
        else
            bankCycle(api, false)
        end
        tripsDone += 1
        api.log("Shuttle trip", tripsDone, "total bought:", totalBought)
    end,
}
